//! Native NVIDIA CUDA inference runtime for Meta Muse Glimmer 1.5 (`30B` dense
//! 3:1 SWA-2048 / global NoPE) with ModelOpt `W4A16_NVFP4` weights, 1M-context unit-scale
//! NVFP4 global KV cache (Split-K), and `DFlash-2` speculative decoding (NVFP4 & BF16 drafters).

use std::{path::Path, sync::Arc, time::Instant};

use anyhow::{Context as _, Result, bail, ensure};
use cudarc::driver::{
    CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, DevicePtr as _, LaunchConfig, sys,
};
use half::bf16;
use safetensors::Dtype;
pub use siphon::muse_glimmer::MuseGlimmerKvMode;
use siphon::{
    BatchMedia, BatchModel, BatchPrefillResult, Checkpoint, MuseGlimmerConfig,
    MuseGlimmerDflashConfig, MuseGlimmerVramBudget, SamplingParams, SpecStepOutput,
    muse_glimmer::{
        MG_DEFAULT_PREFILL_CHUNK, MG_MAX_ATTN_PART_SLOTS, MG_MAX_LOGIT_ROWS, MG_SWA_RING_EXTRA,
    },
    vision::PreparedImage,
};
use siphon_kernels::{ModelKernelProfile, MuseGlimmerProfile};

use crate::{
    gpu::{Cubins, Gpu, KernelArgs},
    muse_glimmer_vision::MuseGlimmerVisionCuda,
};

/// Default prefill chunk size on NVIDIA CUDA GPUs.
pub const DEFAULT_MG_CUDA_PREFILL_CHUNK: usize = MG_DEFAULT_PREFILL_CHUNK;

/// Maximum rows held simultaneously in the `[rows, vocab]` FP32 logits scratch buffer.
const MAX_MG_LOGIT_ROWS: usize = MG_MAX_LOGIT_ROWS;

/// Maximum `n_toks * n_splits` slots allocated in the Split-K attention partial buffers.
const MAX_MG_ATTN_PART_SLOTS: usize = MG_MAX_ATTN_PART_SLOTS;

/// Extra SWA ring slots beyond `sliding_window` (`2048 -> 2080`) so 16-token DFlash-2 verify
/// blocks never overwrite live historical SWA KV entries on draft rejection.
const SWA_RING_EXTRA: usize = MG_SWA_RING_EXTRA;

/// Maximum number of host-RAM SWA+DFlash prefix snapshots retained per slot in the LRU cache.
const MAX_SWA_SNAPSHOTS: usize = 6;

/// Default dynamic decode headroom kept for an active slot when trimming excess reservation
/// to admit a concurrent request into the shared global KV pool.
const SHARED_KV_ACTIVE_HEADROOM: usize = 2048;

/// Result of one DFlash-2 speculative draft + target verify round.
#[derive(Debug, Clone)]
pub struct Dflash2StepResult {
    /// Committed tokens emitted in this round (`1..=16`: accepted drafts + 1 bonus/correction token).
    pub emitted: Vec<u32>,
    /// Number of draft tokens accepted (`0..=15`).
    pub accepted_drafts: usize,
    /// Number of draft tokens proposed (`15`).
    pub proposed_drafts: usize,
}

trait MgArg {
    fn push_arg(self, args: &mut KernelArgs);
}
impl MgArg for u64 {
    #[inline]
    fn push_arg(self, args: &mut KernelArgs) {
        args.u64(self);
    }
}
impl MgArg for u32 {
    #[inline]
    fn push_arg(self, args: &mut KernelArgs) {
        args.u32(self);
    }
}
impl MgArg for i32 {
    #[inline]
    fn push_arg(self, args: &mut KernelArgs) {
        args.i32(self);
    }
}
impl MgArg for f32 {
    #[inline]
    fn push_arg(self, args: &mut KernelArgs) {
        args.f32(self);
    }
}
trait KernelArgsExt {
    fn arg<T: MgArg>(&mut self, v: T) -> &mut Self;
}
impl KernelArgsExt for KernelArgs {
    #[inline]
    fn arg<T: MgArg>(&mut self, v: T) -> &mut Self {
        v.push_arg(self);
        self
    }
}

struct MgKernels {
    _module: Arc<CudaModule>,
    rmsnorm_bf16: CudaFunction,
    post_norm_add_rmsnorm: CudaFunction,
    gemv_nvfp4: CudaFunction,
    gemv_nvfp4_qkvg: CudaFunction,
    gemv_nvfp4_gate_up_swiglu: CudaFunction,
    gemm_nvfp4: CudaFunction,
    gemm_nvfp4_qkvg: CudaFunction,
    gemm_nvfp4_gate_up_swiglu: CudaFunction,
    gemm_nvfp4_prefill: CudaFunction,
    gemm_nvfp4_prefill_qkvg: CudaFunction,
    gemm_nvfp4_prefill_gate_up_swiglu: CudaFunction,
    quant_act_nvfp4: CudaFunction,
    gemm_nvfp4_w4a4: CudaFunction,
    gemm_nvfp4_w4a4_qkvg: CudaFunction,
    gemm_nvfp4_w4a4_gate_up_swiglu: CudaFunction,
    gemm_nvfp4_w4a4_prefill: CudaFunction,
    gemm_nvfp4_w4a4_prefill_qkvg: CudaFunction,
    gemm_nvfp4_w4a4_prefill_gate_up_swiglu: CudaFunction,
    lm_head_nvfp4_w4a4: CudaFunction,
    lm_head_nvfp4: CudaFunction,
    gemm_bf16: CudaFunction,
    gemm_bf16_small_n: CudaFunction,
    qk_norm_rope_kv_bf16: CudaFunction,
    qk_norm_kv_nvfp4: CudaFunction,
    gqa_attn_bf16: CudaFunction,
    gqa_attn_nvfp4_splitk: CudaFunction,
    gqa_attn_splitk_reduce: CudaFunction,
    qk_norm_rope_kv_bf16_batched: CudaFunction,
    qk_norm_kv_nvfp4_batched: CudaFunction,
    gqa_attn_bf16_batched: CudaFunction,
    gqa_attn_nvfp4_splitk_batched: CudaFunction,
    swiglu_bf16: CudaFunction,
    add_inplace_bf16: CudaFunction,
    argmax_f32: CudaFunction,
    sample_topkp_dflash: CudaFunction,
    dflash_qk_norm_rope_kv: CudaFunction,
    dflash_conv_apply: CudaFunction,
    dflash_attn_bf16: CudaFunction,
    dflash_topk_vocab: CudaFunction,
}

impl MgKernels {
    fn load(ctx: &Arc<CudaContext>, modules: &Cubins<'_>) -> Result<Self> {
        let module = modules.load(ctx, "muse_glimmer", None)?;
        let f = |name: &str| modules.load_function(ctx, &module, name);
        Ok(Self {
            rmsnorm_bf16: f("mg_rmsnorm_bf16")?,
            post_norm_add_rmsnorm: f("mg_post_norm_add_rmsnorm_bf16")?,
            gemv_nvfp4: f("mg_gemv_nvfp4_bf16")?,
            gemv_nvfp4_qkvg: f("mg_gemv_nvfp4_qkvg_bf16")?,
            gemv_nvfp4_gate_up_swiglu: f("mg_gemv_nvfp4_gate_up_swiglu_bf16")?,
            gemm_nvfp4: f("mg_gemm_nvfp4_bf16")?,
            gemm_nvfp4_qkvg: f("mg_gemm_nvfp4_qkvg_bf16")?,
            gemm_nvfp4_gate_up_swiglu: f("mg_gemm_nvfp4_gate_up_swiglu_bf16")?,
            gemm_nvfp4_prefill: f("mg_gemm_nvfp4_prefill_bf16")?,
            gemm_nvfp4_prefill_qkvg: f("mg_gemm_nvfp4_prefill_qkvg_bf16")?,
            gemm_nvfp4_prefill_gate_up_swiglu: f("mg_gemm_nvfp4_prefill_gate_up_swiglu_bf16")?,
            quant_act_nvfp4: f("mg_quant_act_nvfp4")?,
            gemm_nvfp4_w4a4: f("mg_gemm_nvfp4_w4a4_bf16")?,
            gemm_nvfp4_w4a4_qkvg: f("mg_gemm_nvfp4_w4a4_qkvg_bf16")?,
            gemm_nvfp4_w4a4_gate_up_swiglu: f("mg_gemm_nvfp4_w4a4_gate_up_swiglu_bf16")?,
            gemm_nvfp4_w4a4_prefill: f("mg_gemm_nvfp4_w4a4_prefill_bf16")?,
            gemm_nvfp4_w4a4_prefill_qkvg: f("mg_gemm_nvfp4_w4a4_prefill_qkvg_bf16")?,
            gemm_nvfp4_w4a4_prefill_gate_up_swiglu: f(
                "mg_gemm_nvfp4_w4a4_prefill_gate_up_swiglu_bf16",
            )?,
            lm_head_nvfp4_w4a4: f("mg_lm_head_nvfp4_w4a4_f32")?,
            lm_head_nvfp4: f("mg_lm_head_nvfp4_f32")?,
            gemm_bf16: f("mg_gemm_bf16")?,
            gemm_bf16_small_n: f("mg_gemm_bf16_small_n")?,
            qk_norm_rope_kv_bf16: f("mg_qk_norm_rope_kv_append_bf16")?,
            qk_norm_kv_nvfp4: f("mg_qk_norm_kv_append_nvfp4")?,
            gqa_attn_bf16: f("mg_gqa_attn_bf16")?,
            gqa_attn_nvfp4_splitk: f("mg_gqa_attn_nvfp4_splitk")?,
            gqa_attn_splitk_reduce: f("mg_gqa_attn_splitk_reduce")?,
            qk_norm_rope_kv_bf16_batched: f("mg_qk_norm_rope_kv_append_bf16_batched")?,
            qk_norm_kv_nvfp4_batched: f("mg_qk_norm_kv_append_nvfp4_batched")?,
            gqa_attn_bf16_batched: f("mg_gqa_attn_bf16_batched")?,
            gqa_attn_nvfp4_splitk_batched: f("mg_gqa_attn_nvfp4_splitk_batched")?,
            swiglu_bf16: f("mg_swiglu_bf16")?,
            add_inplace_bf16: f("mg_add_inplace_bf16")?,
            argmax_f32: f("mg_argmax_f32")?,
            sample_topkp_dflash: f("mg_sample_topkp_dflash_f32")?,
            dflash_qk_norm_rope_kv: f("mg_dflash_qk_norm_rope_kv_append")?,
            dflash_conv_apply: f("mg_dflash_conv_apply")?,
            dflash_attn_bf16: f("mg_dflash_attn_bf16")?,
            dflash_topk_vocab: f("mg_dflash_topk_vocab")?,
            _module: module,
        })
    }
}

const E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

#[inline]
fn fp8_e4m3_to_f32(b: u8) -> f32 {
    let sign = (u32::from(b) & 0x80) << 24;
    let exp4 = (u32::from(b) >> 3) & 0xF;
    let mant = u32::from(b) & 0x7;
    if exp4 == 0 {
        let mag = (mant as f32) * 0.001_953_125;
        if sign != 0 { -mag } else { mag }
    } else {
        f32::from_bits(sign | ((exp4 + 120) << 23) | (mant << 20))
    }
}

#[inline]
const fn bf16_bits_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// Host-resident ModelOpt NVFP4 embedding table (`721.4 MiB` in host RAM, `0 B` VRAM).
///
/// Dequantizes only the requested token rows on CPU matching `mg_embed_nvfp4` bit-for-bit.
struct HostNvfp4Table {
    w_u8: Vec<u8>,
    sc_u8: Vec<u8>,
    gs2: f32,
    vocab_size: usize,
    hidden_size: usize,
}

impl HostNvfp4Table {
    const fn host_byte_len(&self) -> usize {
        self.w_u8.len() + self.sc_u8.len()
    }

    fn dequant_rows_to_bf16_bytes(
        &self,
        tokens: &[u32],
        apply_norm: bool,
        eps: f32,
        out_bytes: &mut [u8],
    ) -> Result<()> {
        let h = self.hidden_size;
        let half_h = h / 2;
        let n_blk = h / 16;
        let row_bytes = h * 2;
        ensure!(
            out_bytes.len() >= tokens.len() * row_bytes,
            "embed staging buffer too small ({} < {})",
            out_bytes.len(),
            tokens.len() * row_bytes
        );

        for (row_idx, &tok) in tokens.iter().enumerate() {
            let dst_off = row_idx * row_bytes;
            if row_idx > 0 && tok == tokens[row_idx - 1] {
                let prev_off = (row_idx - 1) * row_bytes;
                out_bytes.copy_within(prev_off..prev_off + row_bytes, dst_off);
                continue;
            }
            let tok_usize = tok as usize;
            ensure!(
                tok_usize < self.vocab_size,
                "token id {tok} out of range for vocab_size {}",
                self.vocab_size
            );
            let w_row = &self.w_u8[tok_usize * half_h..(tok_usize + 1) * half_h];
            let s_row = &self.sc_u8[tok_usize * n_blk..(tok_usize + 1) * n_blk];
            let dst_row = &mut out_bytes[dst_off..dst_off + row_bytes];

            let mut ss = 0.0_f32;
            for (blk, &sc_byte) in s_row.iter().enumerate() {
                let sc = fp8_e4m3_to_f32(sc_byte) * self.gs2;
                let w_blk = &w_row[blk * 8..(blk + 1) * 8];
                let out_blk = &mut dst_row[blk * 32..(blk + 1) * 32];
                for (j, &byte) in w_blk.iter().enumerate() {
                    let v0 = E2M1_LUT[usize::from(byte & 0xF)] * sc;
                    let v1 = E2M1_LUT[usize::from((byte >> 4) & 0xF)] * sc;
                    let b0 = bf16::from_f32(v0).to_le_bytes();
                    let b1 = bf16::from_f32(v1).to_le_bytes();
                    let off = j * 4;
                    out_blk[off] = b0[0];
                    out_blk[off + 1] = b0[1];
                    out_blk[off + 2] = b1[0];
                    out_blk[off + 3] = b1[1];
                    if apply_norm {
                        ss = v0.mul_add(v0, ss);
                        ss = v1.mul_add(v1, ss);
                    }
                }
            }
            if apply_norm {
                let inv = 1.0_f32 / (ss / h as f32 + eps).sqrt();
                for chunk in dst_row.as_chunks_mut::<2>().0 {
                    let bits = u16::from_le_bytes(*chunk);
                    *chunk = bf16::from_f32(bf16_bits_to_f32(bits) * inv).to_le_bytes();
                }
            }
        }
        Ok(())
    }
}

struct Nvfp4Linear {
    w_u8: CudaSlice<u8>,
    sc_u8: CudaSlice<u8>,
    gs2: f32,
    out_dim: usize,
    in_dim: usize,
}

impl Nvfp4Linear {
    fn byte_len(&self) -> usize {
        self.w_u8.len() + self.sc_u8.len()
    }
}

enum DflashLinear {
    Nvfp4(Nvfp4Linear),
    Bf16 {
        w: CudaSlice<u8>,
        out_dim: usize,
        in_dim: usize,
    },
}

impl DflashLinear {
    fn byte_len(&self) -> usize {
        match self {
            Self::Nvfp4(l) => l.byte_len(),
            Self::Bf16 { w, .. } => w.len(),
        }
    }
}

struct TargetLayerWeights {
    input_norm: CudaSlice<u8>,
    post_attn_norm: CudaSlice<u8>,
    pre_ffn_norm: CudaSlice<u8>,
    post_ffn_norm: CudaSlice<u8>,
    q_proj: Nvfp4Linear,
    k_proj: Nvfp4Linear,
    v_proj: Nvfp4Linear,
    gate_proj: Nvfp4Linear,
    o_proj: Nvfp4Linear,
    mlp_gate: Nvfp4Linear,
    mlp_up: Nvfp4Linear,
    mlp_down: Nvfp4Linear,
}

impl TargetLayerWeights {
    fn byte_len(&self) -> usize {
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

struct TargetWeights {
    embed_tokens: HostNvfp4Table,
    layers: Vec<TargetLayerWeights>,
    final_norm: CudaSlice<u8>,
    lm_head: Nvfp4Linear,
    total_bytes: usize,
}

impl TargetWeights {
    fn load(stream: &Arc<CudaStream>, model_dir: &Path, cfg: &MuseGlimmerConfig) -> Result<Self> {
        let t0 = Instant::now();
        let ckpt = Checkpoint::open(model_dir)?;
        let pfx = cfg.weight_prefix();
        let h = cfg.hidden_size;
        let q_w = cfg.num_attention_heads * cfg.head_dim;
        let kv_w = cfg.num_key_value_heads * cfg.head_dim;
        let inter = cfg.intermediate_size;

        let embed_tokens =
            load_nvfp4_host(&ckpt, &format!("{pfx}embed_tokens"), cfg.vocab_size, h)?;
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

struct DflashConvWeights {
    base_kernel: CudaSlice<u8>,
    kernel_projection: CudaSlice<u8>,
    proj_out_dim: usize,
}

struct DflashLayerWeights {
    input_norm: CudaSlice<u8>,
    post_attn_norm: CudaSlice<u8>,
    q_norm: CudaSlice<u8>,
    k_norm: CudaSlice<u8>,
    q_proj: DflashLinear,
    k_proj: DflashLinear,
    v_proj: DflashLinear,
    o_proj: DflashLinear,
    mlp_gate: DflashLinear,
    mlp_up: DflashLinear,
    mlp_down: DflashLinear,
    attn_conv: DflashConvWeights,
    mlp_conv: DflashConvWeights,
}

struct Dflash2CudaState {
    cfg: MuseGlimmerDflashConfig,
    fc: DflashLinear,
    hidden_norm: CudaSlice<u8>,
    final_norm: CudaSlice<u8>,
    layers: Vec<DflashLayerWeights>,
    sel_hidden_proj: CudaSlice<u8>,
    /// Host-resident candidate selector predecessor codebook (`[vocab, 256]` BF16, `98.7 MiB` RAM, `0 B` VRAM).
    sel_pred_cb: Vec<u16>,
    /// Host-resident candidate selector successor codebook (`[vocab, 256]` BF16, `98.7 MiB` RAM, `0 B` VRAM).
    sel_succ_cb: Vec<u16>,
    kv_k: Vec<CudaSlice<u8>>,
    kv_v: Vec<CudaSlice<u8>>,
    packed_taps: CudaSlice<u8>,
    blk_h: CudaSlice<u8>,
    blk_norm: CudaSlice<u8>,
    blk_conv_delta: CudaSlice<u8>,
    blk_conv_in: CudaSlice<u8>,
    blk_conv_out: CudaSlice<u8>,
    blk_q: CudaSlice<u8>,
    blk_k: CudaSlice<u8>,
    blk_v: CudaSlice<u8>,
    blk_attn_out: CudaSlice<u8>,
    blk_o_out: CudaSlice<u8>,
    blk_gate: CudaSlice<u8>,
    blk_up: CudaSlice<u8>,
    blk_swiglu: CudaSlice<u8>,
    blk_down: CudaSlice<u8>,
    top_ids: CudaSlice<u32>,
    top_vals: CudaSlice<f32>,
    h_proj: CudaSlice<u8>,
    ctx_len: usize,
    total_bytes: usize,
}

impl Dflash2CudaState {
    fn kv_vram_bytes(&self) -> usize {
        self.kv_k.iter().map(CudaSlice::len).sum::<usize>()
            + self.kv_v.iter().map(CudaSlice::len).sum::<usize>()
    }

    fn scratch_vram_bytes(&self) -> usize {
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
    fn load(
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
        let sel_pred_cb = load_bf16_host_u16(
            &ckpt,
            "candidate_selector.predecessor_codebook",
            &[cfg.vocab_size, cfg.selector_rank],
        )?;
        let sel_succ_cb = load_bf16_host_u16(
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

enum LayerKvCache {
    SwaBf16 {
        k: CudaSlice<u8>,
        v: CudaSlice<u8>,
    },
    GlobalBf16 {
        k: CudaSlice<u8>,
        v: CudaSlice<u8>,
    },
    GlobalNvfp4 {
        k_u8: CudaSlice<u8>,
        k_sc: CudaSlice<u8>,
        v_u8: CudaSlice<u8>,
        v_sc: CudaSlice<u8>,
    },
}

impl LayerKvCache {
    fn byte_len(&self) -> usize {
        match self {
            Self::SwaBf16 { k, v } | Self::GlobalBf16 { k, v } => k.len() + v.len(),
            Self::GlobalNvfp4 {
                k_u8,
                k_sc,
                v_u8,
                v_sc,
            } => k_u8.len() + k_sc.len() + v_u8.len() + v_sc.len(),
        }
    }
}

/// Host-RAM snapshot of the 39 SWA-2048 (+32 slack) target rings and optional 5 DFlash-2 SWA rings
/// (`0 B` VRAM, `~119 MiB` host RAM per entry), enabling O(1) bit-exact multi-turn prefix reuse
/// up to 1M tokens while the 13 global linear KV layers stay untouched in place.
struct SwaPrefixSnapshot {
    tokens: Vec<u32>,
    swa_k: Vec<Vec<u8>>,
    swa_v: Vec<Vec<u8>>,
    dflash_k: Vec<Vec<u8>>,
    dflash_v: Vec<Vec<u8>>,
}

/// Per-slot KV position, dynamic global-KV slab reservation, and host-RAM prefix cache state.
struct SlotKvState {
    /// Whether a request is currently running in this slot (`false` once released, though
    /// `live_tokens` and `swa_snaps` remain warm for prefix reuse until overwritten).
    active: bool,
    /// Current token count stored in this slot (`0..=global_limit()`).
    pos: usize,
    /// Start token offset inside the shared global KV pool (`0..total_kv_cap`).
    global_base: usize,
    /// Exclusive end token offset reserved for this slot inside `[0..total_kv_cap]`.
    global_end: usize,
    /// Cache keys currently stored in this slot's KV (`len == pos`).
    live_tokens: Vec<u32>,
    /// Host-RAM LRU of SWA (+ DFlash for slot 0) prefix snapshots (`0 B` VRAM).
    swa_snaps: Vec<SwaPrefixSnapshot>,
    /// Per-slot PRNG state used by `BatchModel` sampling.
    rng_state: u64,
}

impl SlotKvState {
    fn new(global_base: usize, global_end: usize) -> Self {
        Self {
            active: false,
            pos: 0,
            global_base,
            global_end,
            live_tokens: Vec::new(),
            swa_snaps: Vec::with_capacity(MAX_SWA_SNAPSHOTS),
            rng_state: 0,
        }
    }

    #[inline]
    const fn global_limit(&self) -> usize {
        self.global_end.saturating_sub(self.global_base)
    }

    fn invalidate(&mut self) {
        self.pos = 0;
        self.live_tokens.clear();
        self.swa_snaps.clear();
    }
}

#[derive(Clone, Copy)]
enum ForwardKvMode<'a> {
    SingleSlot { slot: usize, pos0: usize },
    BatchedSlots { slots: &'a [usize] },
}

/// Complete NVIDIA CUDA runtime for Meta Muse Glimmer 1.5 (+ optional DFlash-2 & 1M NVFP4 KV).
pub struct MuseGlimmerCudaModel {
    gpu: Gpu,
    cfg: MuseGlimmerConfig,
    weights: TargetWeights,
    kernels: MgKernels,
    kv_mode: MuseGlimmerKvMode,
    capacity: usize,
    max_batch: usize,
    swa_ring_cap: usize,
    swa_slot_bytes: usize,
    max_chunk: usize,
    slots: Vec<SlotKvState>,
    kv_caches: Vec<LayerKvCache>,
    embed_staging: Vec<u8>,
    residual: CudaSlice<u8>,
    normed: CudaSlice<u8>,
    q_buf: CudaSlice<u8>,
    k_buf: CudaSlice<u8>,
    v_buf: CudaSlice<u8>,
    gate_buf: CudaSlice<u8>,
    attn_out: CudaSlice<u8>,
    sub_out: CudaSlice<u8>,
    mlp_act: CudaSlice<u8>,
    part_o: CudaSlice<f32>,
    part_ml: CudaSlice<f32>,
    logits: CudaSlice<f32>,
    argmax_ids: CudaSlice<u32>,
    act_q_u8: CudaSlice<u8>,
    act_q_sc: CudaSlice<u8>,
    act_q_outer: CudaSlice<f32>,
    sample_draft_toks: CudaSlice<u32>,
    sample_q_rows: CudaSlice<f32>,
    sample_rng_u: CudaSlice<f32>,
    sample_out_accept: CudaSlice<u32>,
    sample_out_corr: CudaSlice<u32>,
    sample_out_bonus: CudaSlice<u32>,
    batch_pos_ids: CudaSlice<u32>,
    batch_slot_offsets: CudaSlice<u32>,
    use_w4a4: bool,
    use_w4a4_mlp_prefill: bool,
    lm_head_w4a4: bool,
    dflash: Option<Dflash2CudaState>,
    vision: Option<MuseGlimmerVisionCuda>,
}

impl MuseGlimmerCudaModel {
    /// Creates a single-stream CUDA Muse Glimmer 1.5 engine with optional DFlash-2 drafter.
    pub fn new(
        model_dir: impl AsRef<Path>,
        dflash_dir: Option<&Path>,
        kv_mode: MuseGlimmerKvMode,
        capacity: usize,
    ) -> Result<Self> {
        Self::new_batched(model_dir, dflash_dir, kv_mode, capacity, 1)
    }

    /// Creates a CUDA Muse Glimmer 1.5 engine with up to `max_batch` concurrent request slots
    /// (`1..=16`) sharing a contiguous `capacity`-token global KV pool (with dedicated per-slot
    /// SWA-2048+32 rings and optional solo DFlash-2 drafter on slot 0).
    #[expect(
        clippy::too_many_lines,
        reason = "loads Muse Glimmer config, weights, multi-slot KV caches, and scratch buffers"
    )]
    pub fn new_batched(
        model_dir: impl AsRef<Path>,
        dflash_dir: Option<&Path>,
        kv_mode: MuseGlimmerKvMode,
        capacity: usize,
        max_batch: usize,
    ) -> Result<Self> {
        let max_batch = max_batch.clamp(1, MAX_MG_LOGIT_ROWS);
        let cfg = MuseGlimmerConfig::load(model_dir.as_ref())?;
        let gpu = Gpu::new(0)?;
        let profile = ModelKernelProfile::MuseGlimmer(MuseGlimmerProfile {
            hidden_size: cfg.hidden_size,
            intermediate_size: cfg.intermediate_size,
            n_layers: cfg.num_hidden_layers,
            rms_norm_eps: cfg.rms_norm_eps,
        });
        let modules = Cubins::for_profile(&profile)?;
        let kernels = MgKernels::load(gpu.context(), &modules)?;
        let stream = gpu.stream();
        let weights = TargetWeights::load(stream, model_dir.as_ref(), &cfg)?;
        let max_chunk = DEFAULT_MG_CUDA_PREFILL_CHUNK;
        let cap = capacity.max(cfg.sliding_window);
        let swa_ring_cap = cfg.sliding_window + SWA_RING_EXTRA;

        let kv_w = cfg.num_key_value_heads * cfg.head_dim;
        let q_w = cfg.num_attention_heads * cfg.head_dim;
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let swa_slot_bytes = swa_ring_cap * kv_w * 2;

        let mut kv_caches = Vec::with_capacity(cfg.num_hidden_layers);
        let mut kv_bytes = 0usize;
        for &is_swa in &cfg.is_sliding {
            if is_swa {
                let bytes = swa_slot_bytes * max_batch;
                kv_bytes += bytes * 2;
                kv_caches.push(LayerKvCache::SwaBf16 {
                    k: stream.alloc_zeros::<u8>(bytes)?,
                    v: stream.alloc_zeros::<u8>(bytes)?,
                });
            } else {
                match kv_mode {
                    MuseGlimmerKvMode::Bf16 => {
                        let bytes = cap * kv_w * 2;
                        kv_bytes += bytes * 2;
                        kv_caches.push(LayerKvCache::GlobalBf16 {
                            k: stream.alloc_zeros::<u8>(bytes)?,
                            v: stream.alloc_zeros::<u8>(bytes)?,
                        });
                    }
                    MuseGlimmerKvMode::Nvfp4 => {
                        let data_bytes = cap * cfg.num_key_value_heads * 64;
                        let sc_bytes = cap * cfg.num_key_value_heads * 8;
                        kv_bytes += (data_bytes + sc_bytes) * 2;
                        kv_caches.push(LayerKvCache::GlobalNvfp4 {
                            k_u8: stream.alloc_zeros::<u8>(data_bytes)?,
                            k_sc: stream.alloc_zeros::<u8>(sc_bytes)?,
                            v_u8: stream.alloc_zeros::<u8>(data_bytes)?,
                            v_sc: stream.alloc_zeros::<u8>(sc_bytes)?,
                        });
                    }
                }
            }
        }
        eprintln!(
            "[muse-glimmer-cuda] allocated KV caches (cap={}, streams={}, swa_ring={}, mode={:?}): {:.2} GiB VRAM",
            cap,
            max_batch,
            swa_ring_cap,
            kv_mode,
            kv_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        );

        let part_slots = MAX_MG_ATTN_PART_SLOTS.max(max_chunk);
        // Exact k256 Split-K W4A16 (0-ULP, 1.58-1.61 TB/s on RTX 5090) is default for decode on
        // both sm_120a and sm_89; Blackwell QAT-exact W4A4 MLP prefill (601 TFLOPS) is default
        // on sm_120a (opt-out via SIPHON_MG_W4A4_PREFILL=0); full W4A4 remains opt-in via
        // SIPHON_MG_W4A4=1.
        let use_w4a4 = gpu.arch_caps().block_scaled_mma
            && std::env::var("SIPHON_MG_W4A4").ok().as_deref() == Some("1");
        let use_w4a4_mlp_prefill = gpu.arch_caps().block_scaled_mma
            && std::env::var("SIPHON_MG_W4A4_PREFILL").ok().as_deref() != Some("0");
        let lm_head_w4a4 =
            use_w4a4 && std::env::var("SIPHON_MG_LMHEAD_W4A16").ok().as_deref() != Some("1");
        let dflash = match dflash_dir {
            Some(dir) => Some(Dflash2CudaState::load(stream, dir, &cfg, max_chunk)?),
            None => None,
        };
        let logit_rows = MAX_MG_LOGIT_ROWS.min(max_chunk);
        let max_df_blk = dflash.as_ref().map_or(16, |d| d.cfg.block_size.max(16));
        let max_df_slots = max_df_blk.saturating_sub(1).max(1);
        let max_df_cand = dflash.as_ref().map_or(16, |d| d.cfg.selector_top_k.max(16));
        if let Some(df) = dflash.as_ref() {
            ensure!(
                df.cfg.block_size <= logit_rows,
                "DFlash-2 block_size ({}) exceeds MAX_MG_LOGIT_ROWS ({logit_rows})",
                df.cfg.block_size
            );
        }

        let (act_q_u8_len, act_q_sc_len, act_q_outer_len) = if use_w4a4 {
            let max_k = (5 * h).max(inter);
            (max_chunk * (max_k / 2), max_chunk * (max_k / 16), max_chunk)
        } else if use_w4a4_mlp_prefill {
            let max_k = inter.max(h);
            (max_chunk * (max_k / 2), max_chunk * (max_k / 16), max_chunk)
        } else {
            (1, 1, 1)
        };

        let mut slots = Vec::with_capacity(max_batch);
        slots.push(SlotKvState::new(0, cap));
        for _ in 1..max_batch {
            slots.push(SlotKvState::new(0, 0));
        }

        let model = Self {
            embed_staging: vec![0u8; max_chunk * h * 2],
            residual: stream.alloc_zeros::<u8>(max_chunk * h * 2)?,
            normed: stream.alloc_zeros::<u8>(max_chunk * h * 2)?,
            q_buf: stream.alloc_zeros::<u8>(max_chunk * q_w * 2)?,
            k_buf: stream.alloc_zeros::<u8>(max_chunk * kv_w * 2)?,
            v_buf: stream.alloc_zeros::<u8>(max_chunk * kv_w * 2)?,
            gate_buf: stream.alloc_zeros::<u8>(max_chunk * q_w * 2)?,
            attn_out: stream.alloc_zeros::<u8>(max_chunk * q_w * 2)?,
            sub_out: stream.alloc_zeros::<u8>(max_chunk * h * 2)?,
            mlp_act: stream.alloc_zeros::<u8>(max_chunk * inter * 2)?,
            part_o: stream
                .alloc_zeros::<f32>(part_slots * cfg.num_attention_heads * cfg.head_dim)?,
            part_ml: stream.alloc_zeros::<f32>(part_slots * cfg.num_attention_heads * 2)?,
            logits: stream.alloc_zeros::<f32>(logit_rows * cfg.vocab_size)?,
            argmax_ids: stream.alloc_zeros::<u32>(logit_rows)?,
            act_q_u8: stream.alloc_zeros::<u8>(act_q_u8_len)?,
            act_q_sc: stream.alloc_zeros::<u8>(act_q_sc_len)?,
            act_q_outer: stream.alloc_zeros::<f32>(act_q_outer_len)?,
            sample_draft_toks: stream.alloc_zeros::<u32>(max_df_slots)?,
            sample_q_rows: stream.alloc_zeros::<f32>(max_df_slots * max_df_cand)?,
            sample_rng_u: stream.alloc_zeros::<f32>(max_df_blk * 2)?,
            sample_out_accept: stream.alloc_zeros::<u32>(max_df_slots)?,
            sample_out_corr: stream.alloc_zeros::<u32>(max_df_slots)?,
            sample_out_bonus: stream.alloc_zeros::<u32>(1)?,
            batch_pos_ids: stream.alloc_zeros::<u32>(logit_rows)?,
            batch_slot_offsets: stream.alloc_zeros::<u32>(logit_rows)?,
            use_w4a4,
            use_w4a4_mlp_prefill,
            lm_head_w4a4,
            gpu,
            cfg,
            weights,
            kernels,
            kv_mode,
            capacity: cap,
            max_batch,
            swa_ring_cap,
            swa_slot_bytes,
            max_chunk,
            slots,
            kv_caches,
            dflash,
            vision: None,
        };
        model.verify_vram_budget()?;
        Ok(model)
    }

    /// Formal static VRAM budget for the current engine configuration.
    #[must_use]
    pub fn vram_budget(&self) -> MuseGlimmerVramBudget {
        MuseGlimmerVramBudget::compute(
            &self.cfg,
            self.dflash.as_ref().map(|d| &d.cfg),
            self.vision.as_ref().map(MuseGlimmerVisionCuda::config),
            self.capacity,
            self.max_batch,
            self.kv_mode,
        )
    }

    /// Exact sum of currently allocated persistent GPU device bytes across weights, KV, and scratch.
    #[must_use]
    pub fn actual_allocated_vram_bytes(&self) -> usize {
        self.weights.total_bytes
            + self.dflash.as_ref().map_or(0, |d| d.total_bytes)
            + self
                .vision
                .as_ref()
                .map_or(0, |v| v.weight_vram_bytes() + v.dequant_scratch_bytes())
            + self.actual_kv_vram_bytes()
            + self.actual_target_scratch_vram_bytes()
            + self
                .dflash
                .as_ref()
                .map_or(0, Dflash2CudaState::scratch_vram_bytes)
    }

    fn actual_kv_vram_bytes(&self) -> usize {
        self.kv_caches
            .iter()
            .map(LayerKvCache::byte_len)
            .sum::<usize>()
            + self
                .dflash
                .as_ref()
                .map_or(0, Dflash2CudaState::kv_vram_bytes)
    }

    fn actual_target_scratch_vram_bytes(&self) -> usize {
        self.residual.len()
            + self.normed.len()
            + self.q_buf.len()
            + self.k_buf.len()
            + self.v_buf.len()
            + self.gate_buf.len()
            + self.attn_out.len()
            + self.sub_out.len()
            + self.mlp_act.len()
            + self.part_o.len() * 4
            + self.part_ml.len() * 4
            + self.logits.len() * 4
            + self.argmax_ids.len() * 4
            + self.act_q_u8.len()
            + self.act_q_sc.len()
            + self.act_q_outer.len() * 4
            + self.sample_draft_toks.len() * 4
            + self.sample_q_rows.len() * 4
            + self.sample_rng_u.len() * 4
            + self.sample_out_accept.len() * 4
            + self.sample_out_corr.len() * 4
            + self.sample_out_bonus.len() * 4
            + self.batch_pos_ids.len() * 4
            + self.batch_slot_offsets.len() * 4
    }

    fn verify_vram_budget(&self) -> Result<()> {
        let budget = self.vram_budget();
        let actual_target_w = self.weights.total_bytes;
        let actual_df_w = self.dflash.as_ref().map_or(0, |d| d.total_bytes);
        let actual_vis_w = self
            .vision
            .as_ref()
            .map_or(0, |v| v.weight_vram_bytes() + v.dequant_scratch_bytes());
        let actual_kv = self.actual_kv_vram_bytes();
        let actual_target_s = self.actual_target_scratch_vram_bytes();
        let actual_df_s = self
            .dflash
            .as_ref()
            .map_or(0, Dflash2CudaState::scratch_vram_bytes);
        let actual_total = self.actual_allocated_vram_bytes();

        ensure!(
            actual_target_w <= budget.target_weights_vram,
            "target weights VRAM ({actual_target_w}) exceeded static budget ({})",
            budget.target_weights_vram
        );
        ensure!(
            actual_df_w <= budget.dflash_weights_vram,
            "DFlash-2 weights VRAM ({actual_df_w}) exceeded static budget ({})",
            budget.dflash_weights_vram
        );
        ensure!(
            actual_vis_w <= budget.vision_weights_vram,
            "vision weights VRAM ({actual_vis_w}) exceeded static budget ({})",
            budget.vision_weights_vram
        );
        ensure!(
            actual_kv <= budget.kv_cache_vram,
            "KV cache VRAM ({actual_kv}) exceeded static budget ({})",
            budget.kv_cache_vram
        );
        ensure!(
            actual_target_s <= budget.target_scratch_vram,
            "target scratch VRAM ({actual_target_s}) exceeded static budget ({})",
            budget.target_scratch_vram
        );
        ensure!(
            actual_df_s <= budget.dflash_scratch_vram,
            "DFlash-2 scratch VRAM ({actual_df_s}) exceeded static budget ({})",
            budget.dflash_scratch_vram
        );
        ensure!(
            actual_total <= budget.allocated_idle_vram_bytes(),
            "total allocated idle VRAM ({actual_total}) exceeded static budget ({})",
            budget.allocated_idle_vram_bytes()
        );

        let gib = 1024.0 * 1024.0 * 1024.0;
        eprintln!(
            "[muse-glimmer-cuda] VRAM budget verified: actual_idle={:.3} GiB <= static_alloc={:.3} GiB | idle_bound={:.3} GiB | worst_case_4k_peak_bound={:.3} GiB",
            actual_total as f64 / gib,
            budget.allocated_idle_vram_bytes() as f64 / gib,
            budget.idle_vram_bytes() as f64 / gib,
            budget.worst_case_peak_vram_bytes() as f64 / gib,
        );
        Ok(())
    }

    /// GPU marketing name.
    #[must_use]
    pub fn device_name(&self) -> String {
        self.gpu
            .context()
            .name()
            .unwrap_or_else(|_| "CUDA GPU".to_owned())
    }

    /// Model configuration.
    #[must_use]
    pub const fn config(&self) -> &MuseGlimmerConfig {
        &self.cfg
    }

    /// Global KV mode.
    #[must_use]
    pub const fn kv_mode(&self) -> MuseGlimmerKvMode {
        self.kv_mode
    }

    /// Target + optional drafter weight bytes.
    #[must_use]
    pub fn total_weight_bytes(&self) -> usize {
        self.weights.total_bytes + self.dflash.as_ref().map_or(0, |d| d.total_bytes)
    }

    /// Whether a DFlash-2 speculative drafter is attached.
    #[must_use]
    pub const fn has_dflash(&self) -> bool {
        self.dflash.is_some()
    }

    /// Loads and attaches the Muse Glimmer 1.5 CUDA perception (vision) encoder from `model_dir`.
    pub fn attach_vision(&mut self, model_dir: impl AsRef<Path>) -> Result<()> {
        let vis = MuseGlimmerVisionCuda::load(&self.gpu, model_dir.as_ref())?;
        self.vision = Some(vis);
        self.verify_vram_budget()?;
        Ok(())
    }

    /// Whether the Muse Glimmer 1.5 vision encoder is attached.
    #[must_use]
    pub const fn has_vision(&self) -> bool {
        self.vision.is_some()
    }

    /// Maximum concurrent request slots allocated on this engine.
    #[must_use]
    pub const fn max_batch(&self) -> usize {
        self.max_batch
    }

    /// Aggregate global KV token capacity shared across all slots.
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    /// Current sequence position of slot 0.
    #[must_use]
    pub fn position(&self) -> usize {
        self.slots[0].pos
    }

    /// Resets KV positions for a fresh sequence on slot 0.
    pub fn reset(&mut self) {
        self.reset_slot(0);
    }

    fn reset_slot(&mut self, slot: usize) {
        self.slots[slot].pos = 0;
        self.slots[slot].live_tokens.clear();
        if slot == 0
            && let Some(df) = self.dflash.as_mut()
        {
            df.ctx_len = 0;
        }
    }

    /// Returns sorted, non-overlapping `[start, end)` intervals currently held by active slots
    /// other than `exclude_slot`. When `headroom` is `Some(h)`, excess unused reservation beyond
    /// `pos + h` is released.
    fn other_active_intervals(
        &self,
        exclude_slot: usize,
        headroom: Option<usize>,
    ) -> Vec<(usize, usize)> {
        let mut ivs: Vec<(usize, usize)> = self
            .slots
            .iter()
            .enumerate()
            .filter(|&(i, s)| i != exclude_slot && s.active && s.global_end > s.global_base)
            .map(|(_, s)| {
                let end = match headroom {
                    Some(h) => (s.global_base + s.pos + h).min(s.global_end),
                    None => s.global_end,
                };
                (s.global_base, end)
            })
            .collect();
        ivs.sort_unstable_by_key(|&(lo, _)| lo);
        ivs
    }

    /// Computes free contiguous intervals `[lo, hi)` in `[0, self.capacity)` outside `occupied`.
    fn free_intervals(&self, occupied: &[(usize, usize)]) -> Vec<(usize, usize)> {
        let mut free = Vec::with_capacity(occupied.len() + 1);
        let mut cursor = 0usize;
        for &(lo, hi) in occupied {
            if lo > cursor {
                free.push((cursor, lo));
            }
            cursor = cursor.max(hi);
        }
        if cursor < self.capacity {
            free.push((cursor, self.capacity));
        }
        free
    }

    /// Trims excess unused global KV reservations on active slots other than `exclude_slot`
    /// down to `pos + headroom`.
    fn trim_other_active_reservations(&mut self, exclude_slot: usize, headroom: usize) {
        for (i, s) in self.slots.iter_mut().enumerate() {
            if i != exclude_slot && s.active && s.global_end > s.global_base {
                s.global_end = (s.global_base + s.pos + headroom).min(s.global_end);
            }
        }
    }

    /// Returns `true` if `[lo, hi)` is within `[0, self.capacity]` and disjoint from all
    /// intervals in `occupied`.
    fn span_is_free(&self, lo: usize, hi: usize, occupied: &[(usize, usize)]) -> bool {
        hi <= self.capacity && occupied.iter().all(|&(a, b)| hi <= a || lo >= b)
    }

    /// Invalidates any idle slot whose warm global KV range overlaps `[lo, hi)`.
    fn invalidate_overlapped_idle_slots(&mut self, keep_slot: usize, lo: usize, hi: usize) {
        for (i, s) in self.slots.iter_mut().enumerate() {
            if i == keep_slot || s.active {
                continue;
            }
            let s_hi = s.global_base + s.live_tokens.len();
            if s_hi > s.global_base && !(hi <= s.global_base || lo >= s_hi) {
                s.invalidate();
                s.global_base = 0;
                s.global_end = 0;
            }
        }
    }

    /// Ensures `slot` has room in the shared global KV pool to append `extra` tokens beyond
    /// its current `pos`, dynamically extending `global_end` into adjacent free space when
    /// available.
    fn ensure_slot_growth(&mut self, slot: usize, extra: usize) -> Result<()> {
        let needed_end = self.slots[slot].global_base + self.slots[slot].pos + extra;
        if needed_end <= self.slots[slot].global_end {
            return Ok(());
        }
        let occupied = self.other_active_intervals(slot, None);
        let cur_end = self.slots[slot].global_end;
        if self.span_is_free(cur_end, needed_end, &occupied) {
            self.slots[slot].global_end = needed_end;
            self.invalidate_overlapped_idle_slots(slot, cur_end, needed_end);
            return Ok(());
        }
        for headroom in [SHARED_KV_ACTIVE_HEADROOM, 256, 32, 0] {
            self.trim_other_active_reservations(slot, headroom);
            let occupied = self.other_active_intervals(slot, None);
            if self.span_is_free(cur_end, needed_end, &occupied) {
                self.slots[slot].global_end = needed_end;
                self.invalidate_overlapped_idle_slots(slot, cur_end, needed_end);
                return Ok(());
            }
        }
        bail!(
            "slot {slot} exhausted shared global KV span [{}, {}) while growing by {extra} tokens (pos={})",
            self.slots[slot].global_base,
            self.slots[slot].global_end,
            self.slots[slot].pos
        )
    }

    /// Returns `true` if `slot` can be admitted for `need_tokens` tokens in the shared global
    /// KV pool without evicting any active slot.
    #[must_use]
    pub fn can_admit_slot(&self, slot: usize, need_tokens: usize) -> bool {
        if slot >= self.max_batch || need_tokens > self.capacity {
            return false;
        }
        let occupied = self.other_active_intervals(slot, Some(32));
        let free = self.free_intervals(&occupied);
        free.iter().any(|&(lo, hi)| hi - lo >= need_tokens)
    }

    /// Reserves a contiguous global KV span for `slot` covering at least `need_tokens`,
    /// preserving `slot`'s existing `global_base` in place whenever possible for O(1) prefix
    /// cache reuse. Returns `true` if the existing `global_base` was preserved.
    fn reserve_slot_global_span(
        &mut self,
        slot: usize,
        need_tokens: usize,
        has_warm_prefix: bool,
    ) -> Result<bool> {
        ensure!(
            need_tokens <= self.capacity,
            "prompt ({need_tokens} tokens) exceeds aggregate KV capacity ({})",
            self.capacity
        );
        // Adaptively trim other active slots' unused headroom (capped by a fair share of the
        // aggregate KV pool so no single slot starves concurrent streams on small capacities).
        let fair_headroom =
            (self.capacity / (self.max_batch * 2).max(2)).clamp(32, SHARED_KV_ACTIVE_HEADROOM);
        let headrooms = [fair_headroom, fair_headroom.min(256), 32];
        let mut chosen_occupied = Vec::new();
        let mut preserved_ok = false;
        let mut best_gap: Option<(usize, usize)> = None;
        for headroom in headrooms {
            self.trim_other_active_reservations(slot, headroom);
            let occupied = self.other_active_intervals(slot, None);
            if has_warm_prefix {
                let base = self.slots[slot].global_base;
                if self.span_is_free(base, base + need_tokens, &occupied) {
                    chosen_occupied = occupied;
                    preserved_ok = true;
                    break;
                }
            }
            let free = self.free_intervals(&occupied);
            if let Some(&(lo, hi)) = free
                .iter()
                .filter(|&&(lo, hi)| hi - lo >= need_tokens)
                .max_by_key(|&&(lo, hi)| hi - lo)
            {
                best_gap = Some((lo, hi));
                break;
            }
        }

        if preserved_ok {
            let base = self.slots[slot].global_base;
            let req_end = base + need_tokens;
            let max_end = chosen_occupied
                .iter()
                .find(|&&(lo, _)| lo >= base)
                .map_or(self.capacity, |&(lo, _)| lo);
            self.slots[slot].global_end = max_end;
            self.slots[slot].active = true;
            self.invalidate_overlapped_idle_slots(slot, base, req_end);
            return Ok(true);
        }

        let Some((gap_lo, gap_hi)) = best_gap else {
            bail!(
                "no contiguous free global KV span of {need_tokens} tokens available for slot {slot} (capacity={})",
                self.capacity
            );
        };

        // Prior active slots already retain `fair_headroom` above their `pos`, so placing the
        // new slot cleanly at `gap_lo` distributes space evenly across all `max_batch` streams.
        let base = gap_lo;
        self.slots[slot].invalidate();
        self.slots[slot].global_base = base;
        self.slots[slot].global_end = gap_hi;
        self.slots[slot].active = true;
        if slot == 0
            && let Some(df) = self.dflash.as_mut()
        {
            df.ctx_len = 0;
        }
        self.invalidate_overlapped_idle_slots(slot, base, base + need_tokens);
        Ok(false)
    }

    /// Captures the 39 SWA-2048 (+32 slack) target rings of `slot` and (for slot 0) optional
    /// 5 DFlash-2 SWA rings into `slot`'s host-RAM LRU snapshot cache (`0 B` VRAM).
    fn capture_swa_snapshot_for_slot(&mut self, slot: usize) -> Result<()> {
        let stream = self.gpu.stream();
        let swa_layers = self
            .kv_caches
            .iter()
            .filter(|c| matches!(c, LayerKvCache::SwaBf16 { .. }))
            .count();
        let df_layers = if slot == 0 {
            self.dflash.as_ref().map_or(0, |d| d.kv_k.len())
        } else {
            0
        };
        let swa_off = slot * self.swa_slot_bytes;
        let swa_end = swa_off + self.swa_slot_bytes;

        // Reuse matching token-prefix slot, or evict LRU (index 0) once full, or allocate fresh.
        let mut snap = if let Some(idx) = self.slots[slot]
            .swa_snaps
            .iter()
            .position(|s| s.tokens == self.slots[slot].live_tokens)
        {
            self.slots[slot].swa_snaps.remove(idx)
        } else if self.slots[slot].swa_snaps.len() >= MAX_SWA_SNAPSHOTS {
            self.slots[slot].swa_snaps.remove(0)
        } else {
            let mut swa_k = Vec::with_capacity(swa_layers);
            let mut swa_v = Vec::with_capacity(swa_layers);
            for _ in 0..swa_layers {
                swa_k.push(vec![0u8; self.swa_slot_bytes]);
                swa_v.push(vec![0u8; self.swa_slot_bytes]);
            }
            let mut dflash_k = Vec::with_capacity(df_layers);
            let mut dflash_v = Vec::with_capacity(df_layers);
            if slot == 0
                && let Some(df) = self.dflash.as_ref()
            {
                for (k, v) in df.kv_k.iter().zip(df.kv_v.iter()) {
                    dflash_k.push(vec![0u8; k.len()]);
                    dflash_v.push(vec![0u8; v.len()]);
                }
            }
            SwaPrefixSnapshot {
                tokens: Vec::new(),
                swa_k,
                swa_v,
                dflash_k,
                dflash_v,
            }
        };

        snap.tokens.clear();
        snap.tokens.extend_from_slice(&self.slots[slot].live_tokens);
        let mut s_idx = 0usize;
        for cache in &self.kv_caches {
            if let LayerKvCache::SwaBf16 { k, v } = cache {
                stream.memcpy_dtoh(&k.slice(swa_off..swa_end), &mut snap.swa_k[s_idx])?;
                stream.memcpy_dtoh(&v.slice(swa_off..swa_end), &mut snap.swa_v[s_idx])?;
                s_idx += 1;
            }
        }
        if slot == 0
            && let Some(df) = self.dflash.as_ref()
        {
            for (i, (k, v)) in df.kv_k.iter().zip(df.kv_v.iter()).enumerate() {
                stream.memcpy_dtoh(k, &mut snap.dflash_k[i])?;
                stream.memcpy_dtoh(v, &mut snap.dflash_v[i])?;
            }
        }
        self.slots[slot].swa_snaps.push(snap);
        Ok(())
    }

    /// Restores `slot`'s SWA target rings (and DFlash-2 rings for slot 0) from `swa_snaps[idx]`
    /// (promoting it to MRU) to rewind `slot.pos` to `snap.tokens.len()` while keeping the 13
    /// global linear KV layers intact.
    fn restore_swa_snapshot_for_slot(&mut self, slot: usize, idx: usize) -> Result<usize> {
        let snap = self.slots[slot].swa_snaps.remove(idx);
        let snap_len = snap.tokens.len();
        let swa_off = slot * self.swa_slot_bytes;
        let swa_end = swa_off + self.swa_slot_bytes;
        let stream = self.gpu.stream();
        let mut s_idx = 0usize;
        for cache in &mut self.kv_caches {
            if let LayerKvCache::SwaBf16 { k, v } = cache {
                stream.memcpy_htod(&snap.swa_k[s_idx], &mut k.slice_mut(swa_off..swa_end))?;
                stream.memcpy_htod(&snap.swa_v[s_idx], &mut v.slice_mut(swa_off..swa_end))?;
                s_idx += 1;
            }
        }
        if slot == 0
            && let Some(df) = self.dflash.as_mut()
        {
            for (i, (k, v)) in df.kv_k.iter_mut().zip(df.kv_v.iter_mut()).enumerate() {
                stream.memcpy_htod(&snap.dflash_k[i], k)?;
                stream.memcpy_htod(&snap.dflash_v[i], v)?;
            }
            df.ctx_len = snap_len;
        }
        self.slots[slot].pos = snap_len;
        self.slots[slot].live_tokens.truncate(snap_len);
        self.slots[slot].swa_snaps.push(snap);
        Ok(snap_len)
    }

    /// Prefills `tokens` with exact in-place prefix caching on slot 0 (reusing live KV state
    /// or the SWA+DFlash prefix snapshot whenever `tokens` strictly extends a cached prefix)
    /// and returns `(last_logits, cached_tokens)`.
    pub fn prefill_cached(&mut self, tokens: &[u32]) -> Result<(Vec<f32>, usize)> {
        self.prefill_cached_with_images(tokens, tokens, &[])
    }

    /// Prefills `tokens` with optional multimodal images (`(prompt_offset, &PreparedImage)`) and
    /// exact prefix caching on slot 0 keyed by `cache_key`. Returns `(last_logits, cached_tokens)`.
    pub fn prefill_cached_with_images(
        &mut self,
        tokens: &[u32],
        cache_key: &[u32],
        images: &[(usize, &PreparedImage)],
    ) -> Result<(Vec<f32>, usize)> {
        let (logits, cached, _, _) =
            self.prefill_slot_cached_internal(0, tokens, cache_key, images, &[])?;
        Ok((logits, cached))
    }

    /// Prefills `tokens` into `slot` with exact multi-savepoint host-RAM prefix caching and
    /// selective vision encoding. Returns `(last_logits, cached_tokens, vision_seconds, vision_cached)`.
    #[expect(
        clippy::too_many_lines,
        reason = "shared-KV reservation, prefix cache lookup, selective vision encoding, and multi-savepoint prefill"
    )]
    fn prefill_slot_cached_internal(
        &mut self,
        slot: usize,
        tokens: &[u32],
        cache_key: &[u32],
        images: &[(usize, &PreparedImage)],
        save_points: &[usize],
    ) -> Result<(Vec<f32>, usize, f64, usize)> {
        ensure!(
            slot < self.max_batch,
            "slot {slot} out of bounds (max_batch={})",
            self.max_batch
        );
        ensure!(!tokens.is_empty(), "prefill requires at least one token");
        ensure!(
            cache_key.len() == tokens.len(),
            "cache_key length {} != tokens length {}",
            cache_key.len(),
            tokens.len()
        );
        ensure!(
            tokens.len() <= self.capacity,
            "prefill exceeds capacity {}",
            self.capacity
        );

        let has_warm_prefix = !self.slots[slot].live_tokens.is_empty()
            && self.slots[slot]
                .live_tokens
                .first()
                .zip(cache_key.first())
                .is_some_and(|(a, b)| a == b);
        let preserved = self.reserve_slot_global_span(slot, tokens.len(), has_warm_prefix)?;

        let cached_tokens = if preserved {
            let swa_win = self.cfg.sliding_window;
            let live_len = self.slots[slot].live_tokens.len();
            let lcp_live = self.slots[slot]
                .live_tokens
                .iter()
                .zip(cache_key.iter())
                .take_while(|(a, b)| a == b)
                .count();

            // Exact reuse from live KV state:
            // - Always exact when `lcp_live == live_tokens.len()` (strict extension of live state).
            // - Also exact for any `lcp_live < tokens.len()` if `live_tokens.len() <= swa_win`
            //   (no SWA ring slot in `0..lcp_live` has been overwritten by wrap-around).
            let live_usable = if lcp_live > 0
                && lcp_live < tokens.len()
                && (lcp_live == live_len || live_len <= swa_win)
            {
                lcp_live
            } else {
                0
            };

            // Exact reuse from the host-RAM SWA+DFlash LRU snapshot cache:
            let best_snap = self.slots[slot]
                .swa_snaps
                .iter()
                .enumerate()
                .filter_map(|(idx, snap)| {
                    let n = snap.tokens.len();
                    if n > 0
                        && n < tokens.len()
                        && live_len >= n
                        && self.slots[slot].live_tokens[..n] == snap.tokens[..]
                        && cache_key[..n] == snap.tokens[..]
                    {
                        Some((idx, n))
                    } else {
                        None
                    }
                })
                .max_by_key(|&(_, n)| n);
            let snap_usable = best_snap.map_or(0, |(_, n)| n);

            if live_usable >= snap_usable && live_usable > 0 {
                self.slots[slot].pos = live_usable;
                self.slots[slot].live_tokens.truncate(live_usable);
                if slot == 0
                    && let Some(df) = self.dflash.as_mut()
                {
                    df.ctx_len = live_usable;
                }
                live_usable
            } else if let Some((snap_idx, _)) = best_snap {
                self.restore_swa_snapshot_for_slot(slot, snap_idx)?
            } else {
                self.reset_slot(slot);
                0
            }
        } else {
            0
        };

        // Encode only images that overlap the uncached suffix `[cached_tokens..tokens.len())`.
        let mut encoded_images: Vec<(usize, CudaSlice<u8>, usize)> = Vec::new();
        let mut vision_seconds = 0.0_f64;
        let mut vision_cached = 0usize;
        if !images.is_empty() {
            let need_any = images
                .iter()
                .any(|(off, img)| off.saturating_add(img.tokens()) > cached_tokens);
            for &(off, img) in images {
                if off.saturating_add(img.tokens()) <= cached_tokens {
                    vision_cached += 1;
                }
            }
            if need_any {
                let t_vis = Instant::now();
                let vis = self.vision.as_mut().context(
                    "prompt contains images, but Muse Glimmer vision encoder is not loaded (start with --vision)",
                )?;
                for &(off, img) in images {
                    let n_vis = img.tokens();
                    if off.saturating_add(n_vis) > cached_tokens {
                        let emb = vis.encode_prepared_image_bf16(img)?;
                        encoded_images.push((off, emb, n_vis));
                    }
                }
                vision_seconds = t_vis.elapsed().as_secs_f64();
            }
        }
        let had_encoded_images = !encoded_images.is_empty();

        // Build sorted snapshot boundaries strictly within `(cached_tokens, tokens.len())`:
        // keep up to the last 2 turn-boundary `save_points` (so side-channel calls never evict
        // the prior turn boundary) plus `tokens.len() - 1` (for exact retry/continuation reuse).
        let mut snap_cuts: Vec<usize> = save_points
            .iter()
            .copied()
            .filter(|&p| p > cached_tokens && p < tokens.len() - 1)
            .collect();
        snap_cuts.sort_unstable();
        snap_cuts.dedup();
        if snap_cuts.len() > 2 {
            let keep_from = snap_cuts.len() - 2;
            snap_cuts.drain(..keep_from);
        }
        if tokens.len() - 1 > cached_tokens {
            snap_cuts.push(tokens.len() - 1);
        }

        let prefill_res = {
            let vis_spans: Vec<(usize, &CudaSlice<u8>, usize)> = encoded_images
                .iter()
                .map(|(off, buf, n)| (*off, buf, *n))
                .collect();
            let mut cursor = cached_tokens;
            for cut in snap_cuts {
                if cut > cursor {
                    self.prefill_chunks_for_slot(
                        slot,
                        &tokens[cursor..cut],
                        &cache_key[cursor..cut],
                        &vis_spans,
                        false,
                    )?;
                    self.capture_swa_snapshot_for_slot(slot)?;
                    cursor = cut;
                }
            }
            if cursor == tokens.len() - 1
                && self.slots[slot].pos > 0
                && !self.slots[slot]
                    .swa_snaps
                    .iter()
                    .any(|s| s.tokens == self.slots[slot].live_tokens)
            {
                self.capture_swa_snapshot_for_slot(slot)?;
            }
            self.prefill_chunks_for_slot(
                slot,
                &tokens[cursor..],
                &cache_key[cursor..],
                &vis_spans,
                true,
            )
        };
        drop(encoded_images);
        if had_encoded_images {
            let _ = self.gpu.trim_mem_pool();
        }
        let last_logits = prefill_res?;
        Ok((last_logits, cached_tokens, vision_seconds, vision_cached))
    }

    fn prefill_chunks_for_slot(
        &mut self,
        slot: usize,
        tokens: &[u32],
        cache_keys: &[u32],
        vision_spans: &[(usize, &CudaSlice<u8>, usize)],
        return_last_logits: bool,
    ) -> Result<Vec<f32>> {
        let mut last_logits = Vec::new();
        let mut offset = 0usize;
        while offset < tokens.len() {
            let end = (offset + self.max_chunk).min(tokens.len());
            let chunk = &tokens[offset..end];
            let key_chunk = &cache_keys[offset..end];
            let is_last = return_last_logits && end == tokens.len();
            let pos0 = self.slots[slot].pos;
            self.forward_target_chunk_with_vision(
                chunk,
                ForwardKvMode::SingleSlot { slot, pos0 },
                is_last,
                false,
                false,
                vision_spans,
            )?;
            if slot == 0 && self.dflash.is_some() {
                self.commit_dflash_context(pos0, chunk.len())?;
            }
            self.slots[slot].pos += chunk.len();
            self.slots[slot].live_tokens.extend_from_slice(key_chunk);
            if is_last {
                let v = self.cfg.vocab_size;
                let mut host = vec![0.0_f32; v];
                self.gpu
                    .stream()
                    .memcpy_dtoh(&self.logits.slice(0..v), &mut host)?;
                last_logits = host;
            }
            offset = end;
        }
        Ok(last_logits)
    }

    /// Prefills `tokens` in chunks on slot 0, committing DFlash-2 context KV if attached, and
    /// returns the last token's FP32 logits (`[vocab_size]`).
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        ensure!(!tokens.is_empty(), "prefill requires at least one token");
        self.ensure_slot_growth(0, tokens.len())?;
        self.slots[0].active = true;
        self.prefill_chunks_for_slot(0, tokens, tokens, &[], true)
    }

    /// Prefills `tokens` on slot 0 and returns logits for EVERY position (`[tokens.len() * vocab_size]`).
    pub fn prefill_all_logits(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        ensure!(!tokens.is_empty(), "prefill requires at least one token");
        self.ensure_slot_growth(0, tokens.len())?;
        self.slots[0].active = true;
        let v = self.cfg.vocab_size;
        let logit_chunk = self.max_chunk.min(MAX_MG_LOGIT_ROWS);
        let mut all = Vec::with_capacity(tokens.len() * v);
        let mut offset = 0usize;
        while offset < tokens.len() {
            let chunk = &tokens[offset..(offset + logit_chunk).min(tokens.len())];
            let pos0 = self.slots[0].pos;
            self.forward_target_chunk(chunk, pos0, true, true, false)?;
            self.slots[0].pos += chunk.len();
            self.slots[0].live_tokens.extend_from_slice(chunk);
            let mut host = vec![0.0_f32; chunk.len() * v];
            self.gpu
                .stream()
                .memcpy_dtoh(&self.logits.slice(0..chunk.len() * v), &mut host)?;
            all.extend_from_slice(&host);
            offset += chunk.len();
        }
        Ok(all)
    }

    /// Runs a single target decode step at slot 0's `pos` and returns the FP32 logits vector.
    pub fn step(&mut self, token: u32) -> Result<Vec<f32>> {
        self.ensure_slot_growth(0, 1)?;
        let pos0 = self.slots[0].pos;
        self.forward_target_chunk(&[token], pos0, true, true, false)?;
        if self.dflash.is_some() {
            self.commit_dflash_context(pos0, 1)?;
        }
        self.slots[0].pos += 1;
        self.slots[0].live_tokens.push(token);
        let v = self.cfg.vocab_size;
        let mut host = vec![0.0_f32; v];
        self.gpu
            .stream()
            .memcpy_dtoh(&self.logits.slice(0..v), &mut host)?;
        Ok(host)
    }

    /// Runs a single target decode step on slot 0 with GPU-side greedy argmax (copies 4 B DtoH).
    pub fn step_greedy(&mut self, token: u32) -> Result<u32> {
        self.ensure_slot_growth(0, 1)?;
        let pos0 = self.slots[0].pos;
        self.forward_target_chunk(&[token], pos0, true, true, true)?;
        if self.dflash.is_some() {
            self.commit_dflash_context(pos0, 1)?;
        }
        self.slots[0].pos += 1;
        self.slots[0].live_tokens.push(token);
        let mut out = [0u32; 1];
        self.gpu
            .stream()
            .memcpy_dtoh(&self.argmax_ids.slice(0..1), &mut out)?;
        Ok(out[0])
    }

    /// Runs one batched plain decode step across `slots` (`1..=max_batch`), reading all 52 dense
    /// layers + `lm_head` once for the entire batch, and returns one next token ID per slot.
    pub fn step_batch_tokens(
        &mut self,
        slots: &[usize],
        tokens: &[u32],
        samplings: &[SamplingParams],
    ) -> Result<Vec<u32>> {
        ensure!(
            !slots.is_empty() && slots.len() == tokens.len() && slots.len() == samplings.len(),
            "step_batch_tokens requires equal non-empty slots/tokens/samplings lengths"
        );
        ensure!(
            slots.len() <= MAX_MG_LOGIT_ROWS,
            "batch size {} exceeds MAX_MG_LOGIT_ROWS ({MAX_MG_LOGIT_ROWS})",
            slots.len()
        );
        for &s in slots {
            ensure!(
                s < self.max_batch,
                "slot {s} out of bounds (max_batch={})",
                self.max_batch
            );
            self.ensure_slot_growth(s, 1)?;
        }

        let all_greedy = samplings.iter().all(|s| s.is_greedy());
        self.forward_target_chunk_with_vision(
            tokens,
            ForwardKvMode::BatchedSlots { slots },
            true,
            true,
            all_greedy,
            &[],
        )?;

        for (&s, &tok) in slots.iter().zip(tokens.iter()) {
            self.slots[s].pos += 1;
            self.slots[s].live_tokens.push(tok);
        }

        let b = slots.len();
        if all_greedy {
            let mut ids = vec![0u32; b];
            self.gpu
                .stream()
                .memcpy_dtoh(&self.argmax_ids.slice(0..b), &mut ids)?;
            Ok(ids)
        } else {
            let v = self.cfg.vocab_size;
            let mut host = vec![0.0_f32; b * v];
            self.gpu
                .stream()
                .memcpy_dtoh(&self.logits.slice(0..b * v), &mut host)?;
            let mut out = Vec::with_capacity(b);
            for (bi, (&s, samp)) in slots.iter().zip(samplings.iter()).enumerate() {
                let row = &host[bi * v..(bi + 1) * v];
                out.push(sample_logits_host(row, samp, &mut self.slots[s].rng_state));
            }
            Ok(out)
        }
    }

    /// Runs one DFlash-2 speculative draft + target verify round anchored at `anchor_tok` on slot 0.
    #[expect(
        clippy::too_many_lines,
        reason = "complete DFlash-2 draft, selector walk, target verify, and GPU top-k/top-p sampling round"
    )]
    pub fn step_dflash2(
        &mut self,
        anchor_tok: u32,
        sampling: &SamplingParams,
        rng: &mut u64,
    ) -> Result<Dflash2StepResult> {
        let Some(df) = self.dflash.as_ref() else {
            bail!("step_dflash2 called without an attached DFlash-2 drafter");
        };
        let blk_size = df.cfg.block_size;
        let n_slots = df.cfg.num_draft_tokens();
        let top_k = df.cfg.selector_top_k;
        let vocab = self.cfg.vocab_size;

        if self.ensure_slot_growth(0, blk_size).is_err() {
            let logits = self.step(anchor_tok)?;
            let next = sample_logits_host(&logits, sampling, rng);
            return Ok(Dflash2StepResult {
                emitted: vec![next],
                accepted_drafts: 0,
                proposed_drafts: 0,
            });
        }

        self.run_dflash_draft_gpu(anchor_tok)?;

        let (draft_toks, draft_q_rows) = {
            let df = self.dflash.as_ref().expect("checked");
            let rank = df.cfg.selector_rank;
            let mut ids = vec![0u32; n_slots * top_k];
            let mut vals = vec![0.0_f32; n_slots * top_k];
            let mut h_proj_bytes = vec![0u8; n_slots * rank * 2];
            let stream = self.gpu.stream();
            stream.memcpy_dtoh(&df.top_ids, &mut ids)?;
            stream.memcpy_dtoh(&df.top_vals, &mut vals)?;
            stream.memcpy_dtoh(&df.h_proj, &mut h_proj_bytes)?;
            let h_proj_u16: Vec<u16> = h_proj_bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| u16::from_le_bytes(*c))
                .collect();
            walk_selector_lattice_host(
                anchor_tok,
                &ids,
                &vals,
                &h_proj_u16,
                &df.sel_pred_cb,
                &df.sel_succ_cb,
                n_slots,
                top_k,
                rank,
                sampling.temperature,
                rng,
            )
        };

        let mut verify_toks = Vec::with_capacity(blk_size);
        verify_toks.push(anchor_tok);
        verify_toks.extend_from_slice(&draft_toks);
        let pos0 = self.slots[0].pos;
        let greedy = sampling.temperature <= 0.0;
        self.forward_target_chunk(&verify_toks, pos0, true, true, greedy)?;

        let mut emitted = Vec::with_capacity(blk_size);
        let mut accepted = 0usize;

        if greedy {
            let mut gpu_argmax = vec![0u32; blk_size];
            self.gpu
                .stream()
                .memcpy_dtoh(&self.argmax_ids.slice(0..blk_size), &mut gpu_argmax)?;
            for (e, &cand) in draft_toks.iter().enumerate() {
                let target_tok = gpu_argmax[e];
                if target_tok == cand {
                    emitted.push(cand);
                    accepted += 1;
                } else {
                    emitted.push(target_tok);
                    break;
                }
            }
            if accepted == n_slots {
                emitted.push(gpu_argmax[n_slots]);
            }
        } else {
            // GPU-side exact top-k/top-p/min-p coupled rejection sampling (124 B DtoH vs 12.93 MB).
            let mut flat_q = Vec::with_capacity(n_slots * top_k);
            for row in &draft_q_rows {
                flat_q.extend_from_slice(&row[..top_k]);
            }
            let mut rng_u = Vec::with_capacity(blk_size * 2);
            for _ in 0..(blk_size * 2) {
                rng_u.push(splitmix64_f32(rng));
            }
            let cand_ids_ptr = {
                let df = self.dflash.as_ref().expect("checked");
                df.top_ids.device_ptr(self.gpu.stream()).0
            };
            let stream = self.gpu.stream();
            stream.memcpy_htod(
                &draft_toks,
                &mut self.sample_draft_toks.slice_mut(0..n_slots),
            )?;
            stream.memcpy_htod(
                &flat_q,
                &mut self.sample_q_rows.slice_mut(0..n_slots * top_k),
            )?;
            stream.memcpy_htod(&rng_u, &mut self.sample_rng_u.slice_mut(0..blk_size * 2))?;

            let mut sa = KernelArgs::default();
            sa.arg(self.logits.device_ptr(stream).0)
                .arg(cand_ids_ptr)
                .arg(self.sample_draft_toks.device_ptr(stream).0)
                .arg(self.sample_q_rows.device_ptr(stream).0)
                .arg(self.sample_rng_u.device_ptr(stream).0)
                .arg(self.sample_out_accept.device_ptr(stream).0)
                .arg(self.sample_out_corr.device_ptr(stream).0)
                .arg(self.sample_out_bonus.device_ptr(stream).0)
                .arg(blk_size as u32)
                .arg(n_slots as u32)
                .arg(vocab as u32)
                .arg(top_k as u32)
                .arg(sampling.temperature)
                .arg(sampling.top_k)
                .arg(sampling.top_p)
                .arg(sampling.min_p);
            // SAFETY: matches `mg_sample_topkp_dflash_f32` in `stdlib/muse_glimmer.lam`.
            unsafe {
                sa.launch(
                    stream,
                    &self.kernels.sample_topkp_dflash,
                    lcfg((blk_size as u32, 1, 1), (256, 1, 1)),
                )?;
            }

            let mut acc_flags = vec![0u32; n_slots];
            let mut corr_toks = vec![0u32; n_slots];
            let mut bonus_tok = [0u32; 1];
            stream.memcpy_dtoh(&self.sample_out_accept.slice(0..n_slots), &mut acc_flags)?;
            stream.memcpy_dtoh(&self.sample_out_corr.slice(0..n_slots), &mut corr_toks)?;
            stream.memcpy_dtoh(&self.sample_out_bonus.slice(0..1), &mut bonus_tok)?;

            for (e, &cand) in draft_toks.iter().enumerate() {
                if acc_flags[e] != 0 {
                    emitted.push(cand);
                    accepted += 1;
                } else {
                    emitted.push(corr_toks[e]);
                    break;
                }
            }
            if accepted == n_slots {
                emitted.push(bonus_tok[0]);
            }
        }

        let n_commit = accepted + 1;
        self.commit_dflash_context(pos0, n_commit)?;
        self.slots[0].pos += n_commit;
        self.slots[0]
            .live_tokens
            .extend_from_slice(&verify_toks[..n_commit]);

        Ok(Dflash2StepResult {
            emitted,
            accepted_drafts: accepted,
            proposed_drafts: n_slots,
        })
    }

    fn forward_target_chunk(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        compute_logits: bool,
        all_rows_logits: bool,
        run_argmax: bool,
    ) -> Result<()> {
        self.forward_target_chunk_with_vision(
            tokens,
            ForwardKvMode::SingleSlot { slot: 0, pos0 },
            compute_logits,
            all_rows_logits,
            run_argmax,
            &[],
        )
    }

    #[expect(
        clippy::too_many_lines,
        reason = "launches full 52-layer Muse Glimmer CUDA forward pass (single-slot or batched)"
    )]
    fn forward_target_chunk_with_vision(
        &mut self,
        tokens: &[u32],
        kv_mode: ForwardKvMode<'_>,
        compute_logits: bool,
        all_rows_logits: bool,
        run_argmax: bool,
        vision_spans: &[(usize, &CudaSlice<u8>, usize)],
    ) -> Result<()> {
        let n_toks = tokens.len();
        let h = self.cfg.hidden_size;
        let q_w = self.cfg.num_attention_heads * self.cfg.head_dim;
        let kv_w = self.cfg.num_key_value_heads * self.cfg.head_dim;
        let vocab = self.cfg.vocab_size;
        let stream = self.gpu.stream();
        let w4a4_on = self.use_w4a4 && n_toks > 1;
        let w4a4_prefill_on = w4a4_on || (self.use_w4a4_mlp_prefill && n_toks >= 32);
        let aq_u8 = self.act_q_u8.device_ptr(stream).0;
        let aq_sc = self.act_q_sc.device_ptr(stream).0;
        let aq_out = self.act_q_outer.device_ptr(stream).0;

        // Upload per-slot positions & global KV offsets once for batched decode steps.
        if let ForwardKvMode::BatchedSlots { slots } = kv_mode {
            let pos_host: Vec<u32> = slots.iter().map(|&s| self.slots[s].pos as u32).collect();
            let off_host: Vec<u32> = slots
                .iter()
                .map(|&s| self.slots[s].global_base as u32)
                .collect();
            stream.memcpy_htod(&pos_host, &mut self.batch_pos_ids.slice_mut(0..slots.len()))?;
            stream.memcpy_htod(
                &off_host,
                &mut self.batch_slot_offsets.slice_mut(0..slots.len()),
            )?;
        }

        // 1. Host-resident NVFP4 embed_tokens + weightless RMSNorm (apply_norm = true) -> upload BF16.
        let embed_bytes = n_toks * h * 2;
        self.weights.embed_tokens.dequant_rows_to_bf16_bytes(
            tokens,
            true,
            self.cfg.rms_norm_eps,
            &mut self.embed_staging[..embed_bytes],
        )?;
        stream.memcpy_htod(
            &self.embed_staging[..embed_bytes],
            &mut self.residual.slice_mut(0..embed_bytes),
        )?;

        // Splice encoded vision patch embeddings (already weightless-RMSNormed BF16) over any
        // `<|patch|>` token positions overlapping `[pos0, pos0 + n_toks)`.
        if !vision_spans.is_empty()
            && let ForwardKvMode::SingleSlot { pos0, .. } = kv_mode
        {
            let chunk_end = pos0 + n_toks;
            let row_bytes = h * 2;
            for &(span_start, emb_buf, span_len) in vision_spans {
                let span_end = span_start.saturating_add(span_len);
                let ov_lo = pos0.max(span_start);
                let ov_hi = chunk_end.min(span_end);
                if ov_lo < ov_hi {
                    let src_b = (ov_lo - span_start) * row_bytes;
                    let dst_b = (ov_lo - pos0) * row_bytes;
                    let copy_b = (ov_hi - ov_lo) * row_bytes;
                    stream.memcpy_dtod(
                        &emb_buf.slice(src_b..src_b + copy_b),
                        &mut self.residual.slice_mut(dst_b..dst_b + copy_b),
                    )?;
                }
            }
        }

        // Initial input_layernorm for layer 0 (centered +1)
        launch_rmsnorm(
            stream,
            &self.kernels.rmsnorm_bf16,
            self.residual.device_ptr(stream).0,
            self.weights.layers[0].input_norm.device_ptr(stream).0,
            self.normed.device_ptr(stream).0,
            self.cfg.rms_norm_eps,
            h as u32,
            n_toks as u32,
            1,
        )?;

        let capture_taps = matches!(kv_mode, ForwardKvMode::SingleSlot { slot: 0, .. });
        let tap_ids: Vec<usize> = if capture_taps {
            self.dflash
                .as_ref()
                .map(|d| d.cfg.target_layer_ids.clone())
                .unwrap_or_default()
        } else {
            Vec::new()
        };

        for l in 0..self.cfg.num_hidden_layers {
            if let Some(tap_idx) = tap_ids.iter().position(|&id| id == l)
                && let Some(df) = self.dflash.as_mut()
            {
                let row_bytes = h * 2;
                let copy = sys::CUDA_MEMCPY2D_v2 {
                    srcXInBytes: 0,
                    srcY: 0,
                    srcMemoryType: sys::CUmemorytype_enum::CU_MEMORYTYPE_DEVICE,
                    srcHost: std::ptr::null(),
                    srcDevice: self.residual.device_ptr(stream).0,
                    srcArray: std::ptr::null_mut(),
                    srcPitch: row_bytes,
                    dstXInBytes: tap_idx * row_bytes,
                    dstY: 0,
                    dstMemoryType: sys::CUmemorytype_enum::CU_MEMORYTYPE_DEVICE,
                    dstHost: std::ptr::null_mut(),
                    dstDevice: df.packed_taps.device_ptr(stream).0,
                    dstArray: std::ptr::null_mut(),
                    dstPitch: 5 * row_bytes,
                    WidthInBytes: row_bytes,
                    Height: n_toks,
                };
                // SAFETY: `residual` holds `[n_toks, h]` BF16 and `packed_taps` holds `[max_chunk, 5, h]` BF16.
                unsafe { sys::cuMemcpy2DAsync_v2(&raw const copy, stream.cu_stream()) }
                    .result()
                    .context("cuMemcpy2DAsync_v2 packing DFlash-2 tap")?;
            }

            let lw = &self.weights.layers[l];
            let is_swa = self.cfg.is_sliding[l];

            if n_toks == 1 {
                launch_nvfp4_qkvg_gemv(
                    stream,
                    &self.kernels,
                    self.normed.device_ptr(stream).0,
                    &lw.q_proj,
                    &lw.k_proj,
                    &lw.v_proj,
                    &lw.gate_proj,
                    self.q_buf.device_ptr(stream).0,
                    self.k_buf.device_ptr(stream).0,
                    self.v_buf.device_ptr(stream).0,
                    self.gate_buf.device_ptr(stream).0,
                )?;
            } else if w4a4_prefill_on {
                launch_quant_act_nvfp4(
                    stream,
                    &self.kernels.quant_act_nvfp4,
                    self.normed.device_ptr(stream).0,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    n_toks,
                    h,
                )?;
                launch_nvfp4_w4a4_qkvg(
                    stream,
                    &self.kernels,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    &lw.q_proj,
                    &lw.k_proj,
                    &lw.v_proj,
                    &lw.gate_proj,
                    self.q_buf.device_ptr(stream).0,
                    self.k_buf.device_ptr(stream).0,
                    self.v_buf.device_ptr(stream).0,
                    self.gate_buf.device_ptr(stream).0,
                    n_toks,
                )?;
            } else {
                launch_nvfp4_qkvg(
                    stream,
                    &self.kernels,
                    self.normed.device_ptr(stream).0,
                    &lw.q_proj,
                    &lw.k_proj,
                    &lw.v_proj,
                    &lw.gate_proj,
                    self.q_buf.device_ptr(stream).0,
                    self.k_buf.device_ptr(stream).0,
                    self.v_buf.device_ptr(stream).0,
                    self.gate_buf.device_ptr(stream).0,
                    n_toks,
                )?;
            }

            match kv_mode {
                ForwardKvMode::SingleSlot { slot, pos0 } => {
                    self.launch_layer_kv_attn_single(l, is_swa, slot, pos0, n_toks, 0, q_w, kv_w)?;
                }
                ForwardKvMode::BatchedSlots { slots } => {
                    self.launch_layer_kv_attn_batched(l, is_swa, slots, q_w, kv_w)?;
                }
            }

            if w4a4_prefill_on {
                launch_quant_act_nvfp4(
                    stream,
                    &self.kernels.quant_act_nvfp4,
                    self.attn_out.device_ptr(stream).0,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    n_toks,
                    lw.o_proj.in_dim,
                )?;
                launch_nvfp4_w4a4_linear(
                    stream,
                    &self.kernels,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    &lw.o_proj,
                    self.sub_out.device_ptr(stream).0,
                    n_toks,
                )?;
            } else {
                launch_nvfp4_linear(
                    stream,
                    &self.kernels,
                    self.attn_out.device_ptr(stream).0,
                    &lw.o_proj,
                    self.sub_out.device_ptr(stream).0,
                    n_toks,
                )?;
            }

            launch_post_norm_add_rmsnorm(
                stream,
                &self.kernels.post_norm_add_rmsnorm,
                self.residual.device_ptr(stream).0,
                self.sub_out.device_ptr(stream).0,
                lw.post_attn_norm.device_ptr(stream).0,
                lw.pre_ffn_norm.device_ptr(stream).0,
                self.normed.device_ptr(stream).0,
                self.cfg.post_norm_eps,
                self.cfg.rms_norm_eps,
                h as u32,
                n_toks as u32,
                1,
            )?;

            if n_toks == 1 {
                launch_nvfp4_gate_up_swiglu(
                    stream,
                    &self.kernels,
                    self.normed.device_ptr(stream).0,
                    &lw.mlp_gate,
                    &lw.mlp_up,
                    self.mlp_act.device_ptr(stream).0,
                    1,
                )?;
                launch_nvfp4_linear(
                    stream,
                    &self.kernels,
                    self.mlp_act.device_ptr(stream).0,
                    &lw.mlp_down,
                    self.sub_out.device_ptr(stream).0,
                    1,
                )?;
            } else if w4a4_on || (self.use_w4a4_mlp_prefill && n_toks >= 32) {
                launch_quant_act_nvfp4(
                    stream,
                    &self.kernels.quant_act_nvfp4,
                    self.normed.device_ptr(stream).0,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    n_toks,
                    h,
                )?;
                launch_nvfp4_w4a4_gate_up_swiglu(
                    stream,
                    &self.kernels,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    &lw.mlp_gate,
                    &lw.mlp_up,
                    self.mlp_act.device_ptr(stream).0,
                    n_toks,
                )?;
                launch_quant_act_nvfp4(
                    stream,
                    &self.kernels.quant_act_nvfp4,
                    self.mlp_act.device_ptr(stream).0,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    n_toks,
                    lw.mlp_down.in_dim,
                )?;
                launch_nvfp4_w4a4_linear(
                    stream,
                    &self.kernels,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    &lw.mlp_down,
                    self.sub_out.device_ptr(stream).0,
                    n_toks,
                )?;
            } else {
                launch_nvfp4_gate_up_swiglu(
                    stream,
                    &self.kernels,
                    self.normed.device_ptr(stream).0,
                    &lw.mlp_gate,
                    &lw.mlp_up,
                    self.mlp_act.device_ptr(stream).0,
                    n_toks,
                )?;
                launch_nvfp4_linear(
                    stream,
                    &self.kernels,
                    self.mlp_act.device_ptr(stream).0,
                    &lw.mlp_down,
                    self.sub_out.device_ptr(stream).0,
                    n_toks,
                )?;
            }

            let has_next = l + 1 < self.cfg.num_hidden_layers;
            let next_w = if has_next {
                self.weights.layers[l + 1].input_norm.device_ptr(stream).0
            } else {
                lw.input_norm.device_ptr(stream).0
            };
            launch_post_norm_add_rmsnorm(
                stream,
                &self.kernels.post_norm_add_rmsnorm,
                self.residual.device_ptr(stream).0,
                self.sub_out.device_ptr(stream).0,
                lw.post_ffn_norm.device_ptr(stream).0,
                next_w,
                self.normed.device_ptr(stream).0,
                self.cfg.post_norm_eps,
                self.cfg.rms_norm_eps,
                h as u32,
                n_toks as u32,
                u32::from(has_next),
            )?;
        }

        if compute_logits {
            let (rows, row_byte_off) = if all_rows_logits {
                (n_toks, 0u64)
            } else {
                (1usize, ((n_toks - 1) * h * 2) as u64)
            };
            launch_rmsnorm(
                stream,
                &self.kernels.rmsnorm_bf16,
                self.residual.device_ptr(stream).0 + row_byte_off,
                self.weights.final_norm.device_ptr(stream).0,
                self.normed.device_ptr(stream).0,
                self.cfg.rms_norm_eps,
                h as u32,
                rows as u32,
                0,
            )?;
            if rows > 1 && self.lm_head_w4a4 {
                launch_quant_act_nvfp4(
                    stream,
                    &self.kernels.quant_act_nvfp4,
                    self.normed.device_ptr(stream).0,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    rows,
                    h,
                )?;
                let mut lm = KernelArgs::default();
                lm.arg(aq_u8)
                    .arg(aq_sc)
                    .arg(aq_out)
                    .arg(self.weights.lm_head.w_u8.device_ptr(stream).0)
                    .arg(self.weights.lm_head.sc_u8.device_ptr(stream).0)
                    .arg(self.logits.device_ptr(stream).0)
                    .arg(self.weights.lm_head.gs2)
                    .arg(self.cfg.output_multiplier)
                    .arg(self.cfg.final_logit_softcapping)
                    .arg(rows as u32)
                    .arg(vocab as u32)
                    .arg(h as u32);
                // SAFETY: matches `mg_lm_head_nvfp4_w4a4_f32`.
                unsafe {
                    lm.launch(
                        stream,
                        &self.kernels.lm_head_nvfp4_w4a4,
                        lcfg(
                            ((vocab as u32).div_ceil(32), (rows as u32).div_ceil(16), 1),
                            (128, 1, 1),
                        ),
                    )?;
                }
            } else {
                let grid_x = if rows == 1 {
                    (vocab as u32).div_ceil(8)
                } else {
                    (vocab as u32).div_ceil(16)
                };
                let grid_y = if rows == 1 {
                    1
                } else {
                    (rows as u32).div_ceil(16)
                };
                let mut lm = KernelArgs::default();
                lm.arg(self.normed.device_ptr(stream).0)
                    .arg(self.weights.lm_head.w_u8.device_ptr(stream).0)
                    .arg(self.weights.lm_head.sc_u8.device_ptr(stream).0)
                    .arg(self.logits.device_ptr(stream).0)
                    .arg(self.weights.lm_head.gs2)
                    .arg(self.cfg.output_multiplier)
                    .arg(self.cfg.final_logit_softcapping)
                    .arg(rows as u32)
                    .arg(vocab as u32)
                    .arg(h as u32);
                let block_x = if rows == 1 { 128 } else { 64 };
                // SAFETY: matches `mg_lm_head_nvfp4_f32` (128t for M=1 GEMV, 64t for M>1 k256 Split-K).
                unsafe {
                    lm.launch(
                        stream,
                        &self.kernels.lm_head_nvfp4,
                        lcfg((grid_x, grid_y, 1), (block_x, 1, 1)),
                    )?;
                }
            }
            if run_argmax {
                let mut am = KernelArgs::default();
                am.arg(self.logits.device_ptr(stream).0)
                    .arg(self.argmax_ids.device_ptr(stream).0)
                    .arg(rows as u32)
                    .arg(vocab as u32);
                // SAFETY: matches `mg_argmax_f32`.
                unsafe {
                    am.launch(
                        stream,
                        &self.kernels.argmax_f32,
                        lcfg((rows as u32, 1, 1), (256, 1, 1)),
                    )?;
                }
            }
        }

        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "launches per-layer KV append and GQA attention for one slot slice"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "handles SWA BF16, global BF16, and global NVFP4 Split-K cache paths"
    )]
    fn launch_layer_kv_attn_single(
        &self,
        layer: usize,
        is_swa: bool,
        slot: usize,
        pos0: usize,
        n_toks: usize,
        row_offset: usize,
        q_w: usize,
        kv_w: usize,
    ) -> Result<()> {
        let stream = self.gpu.stream();
        let q_ptr = self.q_buf.device_ptr(stream).0 + (row_offset * q_w * 2) as u64;
        let k_ptr = self.k_buf.device_ptr(stream).0 + (row_offset * kv_w * 2) as u64;
        let v_ptr = self.v_buf.device_ptr(stream).0 + (row_offset * kv_w * 2) as u64;
        let g_ptr = self.gate_buf.device_ptr(stream).0 + (row_offset * q_w * 2) as u64;
        let o_ptr = self.attn_out.device_ptr(stream).0 + (row_offset * q_w * 2) as u64;
        let global_base = self.slots[slot].global_base;
        let slot_limit = self.slots[slot].global_limit().max(pos0 + n_toks);

        match &self.kv_caches[layer] {
            LayerKvCache::SwaBf16 { k: kv_k, v: kv_v } => {
                let swa_off = (slot * self.swa_slot_bytes) as u64;
                let mut a = KernelArgs::default();
                a.arg(q_ptr)
                    .arg(k_ptr)
                    .arg(v_ptr)
                    .arg(kv_k.device_ptr(stream).0 + swa_off)
                    .arg(kv_v.device_ptr(stream).0 + swa_off)
                    .arg(pos0 as u32)
                    .arg(n_toks as u32)
                    .arg(self.cfg.num_attention_heads as u32)
                    .arg(self.cfg.num_key_value_heads as u32)
                    .arg(self.cfg.head_dim as u32)
                    .arg(self.cfg.rms_norm_eps)
                    .arg(self.cfg.rope_theta)
                    .arg(u32::from(is_swa))
                    .arg(self.swa_ring_cap as u32)
                    .arg(1u32);
                // SAFETY: matches `mg_qk_norm_rope_kv_append_bf16`.
                unsafe {
                    a.launch(
                        stream,
                        &self.kernels.qk_norm_rope_kv_bf16,
                        lcfg(
                            (
                                (self.cfg.num_attention_heads + self.cfg.num_key_value_heads)
                                    as u32,
                                n_toks as u32,
                                1,
                            ),
                            (64, 1, 1),
                        ),
                    )?;
                }
                let mut b = KernelArgs::default();
                b.arg(q_ptr)
                    .arg(kv_k.device_ptr(stream).0 + swa_off)
                    .arg(kv_v.device_ptr(stream).0 + swa_off)
                    .arg(g_ptr)
                    .arg(o_ptr)
                    .arg(pos0 as u32)
                    .arg(n_toks as u32)
                    .arg(self.cfg.num_attention_heads as u32)
                    .arg(self.cfg.num_key_value_heads as u32)
                    .arg(self.cfg.head_dim as u32)
                    .arg(self.cfg.attn_scale())
                    .arg(self.cfg.sliding_window as u32)
                    .arg(self.swa_ring_cap as u32)
                    .arg(1u32)
                    .arg(1u32);
                // SAFETY: matches `mg_gqa_attn_bf16` (4-warp GQA-16 Tensor Core).
                unsafe {
                    b.launch(
                        stream,
                        &self.kernels.gqa_attn_bf16,
                        lcfg(
                            (self.cfg.num_key_value_heads as u32, n_toks as u32, 1),
                            (128, 1, 1),
                        ),
                    )?;
                }
            }
            LayerKvCache::GlobalBf16 { k: kv_k, v: kv_v } => {
                let g_off = (global_base * kv_w * 2) as u64;
                let mut a = KernelArgs::default();
                a.arg(q_ptr)
                    .arg(k_ptr)
                    .arg(v_ptr)
                    .arg(kv_k.device_ptr(stream).0 + g_off)
                    .arg(kv_v.device_ptr(stream).0 + g_off)
                    .arg(pos0 as u32)
                    .arg(n_toks as u32)
                    .arg(self.cfg.num_attention_heads as u32)
                    .arg(self.cfg.num_key_value_heads as u32)
                    .arg(self.cfg.head_dim as u32)
                    .arg(self.cfg.rms_norm_eps)
                    .arg(self.cfg.rope_theta)
                    .arg(0u32)
                    .arg(slot_limit as u32)
                    .arg(0u32);
                // SAFETY: matches `mg_qk_norm_rope_kv_append_bf16`.
                unsafe {
                    a.launch(
                        stream,
                        &self.kernels.qk_norm_rope_kv_bf16,
                        lcfg(
                            (
                                (self.cfg.num_attention_heads + self.cfg.num_key_value_heads)
                                    as u32,
                                n_toks as u32,
                                1,
                            ),
                            (64, 1, 1),
                        ),
                    )?;
                }
                let mut b = KernelArgs::default();
                b.arg(q_ptr)
                    .arg(kv_k.device_ptr(stream).0 + g_off)
                    .arg(kv_v.device_ptr(stream).0 + g_off)
                    .arg(g_ptr)
                    .arg(o_ptr)
                    .arg(pos0 as u32)
                    .arg(n_toks as u32)
                    .arg(self.cfg.num_attention_heads as u32)
                    .arg(self.cfg.num_key_value_heads as u32)
                    .arg(self.cfg.head_dim as u32)
                    .arg(self.cfg.attn_scale())
                    .arg(0u32)
                    .arg(slot_limit as u32)
                    .arg(0u32)
                    .arg(1u32);
                // SAFETY: matches `mg_gqa_attn_bf16` (4-warp GQA-16 Tensor Core).
                unsafe {
                    b.launch(
                        stream,
                        &self.kernels.gqa_attn_bf16,
                        lcfg(
                            (self.cfg.num_key_value_heads as u32, n_toks as u32, 1),
                            (128, 1, 1),
                        ),
                    )?;
                }
            }
            LayerKvCache::GlobalNvfp4 {
                k_u8,
                k_sc,
                v_u8,
                v_sc,
            } => {
                let data_off = (global_base * self.cfg.num_key_value_heads * 64) as u64;
                let sc_off = (global_base * self.cfg.num_key_value_heads * 8) as u64;
                let mut a = KernelArgs::default();
                a.arg(q_ptr)
                    .arg(k_ptr)
                    .arg(v_ptr)
                    .arg(k_u8.device_ptr(stream).0 + data_off)
                    .arg(k_sc.device_ptr(stream).0 + sc_off)
                    .arg(v_u8.device_ptr(stream).0 + data_off)
                    .arg(v_sc.device_ptr(stream).0 + sc_off)
                    .arg(pos0 as u32)
                    .arg(n_toks as u32)
                    .arg(self.cfg.num_attention_heads as u32)
                    .arg(self.cfg.num_key_value_heads as u32)
                    .arg(self.cfg.head_dim as u32)
                    .arg(self.cfg.rms_norm_eps);
                // SAFETY: matches `mg_qk_norm_kv_append_nvfp4`.
                unsafe {
                    a.launch(
                        stream,
                        &self.kernels.qk_norm_kv_nvfp4,
                        lcfg(
                            (
                                (self.cfg.num_attention_heads + self.cfg.num_key_value_heads)
                                    as u32,
                                n_toks as u32,
                                1,
                            ),
                            (128, 1, 1),
                        ),
                    )?;
                }
                let seq_end = pos0 + n_toks;
                let n_splits = choose_attn_splits(seq_end, n_toks);
                let mut b = KernelArgs::default();
                b.arg(q_ptr)
                    .arg(k_u8.device_ptr(stream).0 + data_off)
                    .arg(k_sc.device_ptr(stream).0 + sc_off)
                    .arg(v_u8.device_ptr(stream).0 + data_off)
                    .arg(v_sc.device_ptr(stream).0 + sc_off)
                    .arg(self.part_o.device_ptr(stream).0)
                    .arg(self.part_ml.device_ptr(stream).0)
                    .arg(pos0 as u32)
                    .arg(n_toks as u32)
                    .arg(self.cfg.num_attention_heads as u32)
                    .arg(self.cfg.num_key_value_heads as u32)
                    .arg(self.cfg.head_dim as u32)
                    .arg(self.cfg.attn_scale())
                    .arg(n_splits);
                // SAFETY: matches `mg_gqa_attn_nvfp4_splitk` (4-warp GQA-16 Tensor Core).
                unsafe {
                    b.launch(
                        stream,
                        &self.kernels.gqa_attn_nvfp4_splitk,
                        lcfg(
                            (self.cfg.num_key_value_heads as u32, n_toks as u32, n_splits),
                            (128, 1, 1),
                        ),
                    )?;
                }
                let mut r = KernelArgs::default();
                r.arg(self.part_o.device_ptr(stream).0)
                    .arg(self.part_ml.device_ptr(stream).0)
                    .arg(g_ptr)
                    .arg(o_ptr)
                    .arg(n_toks as u32)
                    .arg(self.cfg.num_attention_heads as u32)
                    .arg(self.cfg.head_dim as u32)
                    .arg(n_splits)
                    .arg(1u32);
                // SAFETY: matches `mg_gqa_attn_splitk_reduce`.
                unsafe {
                    r.launch(
                        stream,
                        &self.kernels.gqa_attn_splitk_reduce,
                        lcfg(
                            (self.cfg.num_attention_heads as u32, n_toks as u32, 1),
                            (128, 1, 1),
                        ),
                    )?;
                }
            }
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "dispatches single-launch batched SWA BF16 and Global NVFP4 Split-K attention"
    )]
    fn launch_layer_kv_attn_batched(
        &self,
        layer: usize,
        is_swa: bool,
        slots: &[usize],
        q_w: usize,
        kv_w: usize,
    ) -> Result<()> {
        let stream = self.gpu.stream();
        let batch = slots.len();
        let contiguous_prefix = slots.iter().enumerate().all(|(i, &s)| i == s);
        let q_ptr = self.q_buf.device_ptr(stream).0;
        let k_ptr = self.k_buf.device_ptr(stream).0;
        let v_ptr = self.v_buf.device_ptr(stream).0;
        let g_ptr = self.gate_buf.device_ptr(stream).0;
        let o_ptr = self.attn_out.device_ptr(stream).0;
        let pos_ptr = self.batch_pos_ids.device_ptr(stream).0;
        let off_ptr = self.batch_slot_offsets.device_ptr(stream).0;

        match &self.kv_caches[layer] {
            LayerKvCache::SwaBf16 { k: kv_k, v: kv_v } if contiguous_prefix => {
                let slot_kv_stride = (self.swa_ring_cap * kv_w) as u32;
                let mut a = KernelArgs::default();
                a.arg(q_ptr)
                    .arg(k_ptr)
                    .arg(v_ptr)
                    .arg(kv_k.device_ptr(stream).0)
                    .arg(kv_v.device_ptr(stream).0)
                    .arg(pos_ptr)
                    .arg(batch as u32)
                    .arg(self.cfg.num_attention_heads as u32)
                    .arg(self.cfg.num_key_value_heads as u32)
                    .arg(self.cfg.head_dim as u32)
                    .arg(self.cfg.rms_norm_eps)
                    .arg(self.cfg.rope_theta)
                    .arg(u32::from(is_swa))
                    .arg(self.swa_ring_cap as u32)
                    .arg(1u32)
                    .arg(slot_kv_stride);
                // SAFETY: matches `mg_qk_norm_rope_kv_append_bf16_batched`.
                unsafe {
                    a.launch(
                        stream,
                        &self.kernels.qk_norm_rope_kv_bf16_batched,
                        lcfg(
                            (
                                (self.cfg.num_attention_heads + self.cfg.num_key_value_heads)
                                    as u32,
                                batch as u32,
                                1,
                            ),
                            (64, 1, 1),
                        ),
                    )?;
                }
                let mut b = KernelArgs::default();
                b.arg(q_ptr)
                    .arg(kv_k.device_ptr(stream).0)
                    .arg(kv_v.device_ptr(stream).0)
                    .arg(g_ptr)
                    .arg(o_ptr)
                    .arg(pos_ptr)
                    .arg(batch as u32)
                    .arg(self.cfg.num_attention_heads as u32)
                    .arg(self.cfg.num_key_value_heads as u32)
                    .arg(self.cfg.head_dim as u32)
                    .arg(self.cfg.attn_scale())
                    .arg(self.cfg.sliding_window as u32)
                    .arg(self.swa_ring_cap as u32)
                    .arg(1u32)
                    .arg(1u32)
                    .arg(slot_kv_stride);
                // SAFETY: matches `mg_gqa_attn_bf16_batched` (4-warp GQA-16 Tensor Core).
                unsafe {
                    b.launch(
                        stream,
                        &self.kernels.gqa_attn_bf16_batched,
                        lcfg(
                            (self.cfg.num_key_value_heads as u32, batch as u32, 1),
                            (128, 1, 1),
                        ),
                    )?;
                }
            }
            LayerKvCache::GlobalNvfp4 {
                k_u8,
                k_sc,
                v_u8,
                v_sc,
            } => {
                let mut a = KernelArgs::default();
                a.arg(q_ptr)
                    .arg(k_ptr)
                    .arg(v_ptr)
                    .arg(k_u8.device_ptr(stream).0)
                    .arg(k_sc.device_ptr(stream).0)
                    .arg(v_u8.device_ptr(stream).0)
                    .arg(v_sc.device_ptr(stream).0)
                    .arg(pos_ptr)
                    .arg(off_ptr)
                    .arg(batch as u32)
                    .arg(self.cfg.num_attention_heads as u32)
                    .arg(self.cfg.num_key_value_heads as u32)
                    .arg(self.cfg.head_dim as u32)
                    .arg(self.cfg.rms_norm_eps);
                // SAFETY: matches `mg_qk_norm_kv_append_nvfp4_batched`.
                unsafe {
                    a.launch(
                        stream,
                        &self.kernels.qk_norm_kv_nvfp4_batched,
                        lcfg(
                            (
                                (self.cfg.num_attention_heads + self.cfg.num_key_value_heads)
                                    as u32,
                                batch as u32,
                                1,
                            ),
                            (128, 1, 1),
                        ),
                    )?;
                }
                let max_seq_end = slots
                    .iter()
                    .map(|&s| self.slots[s].pos + 1)
                    .max()
                    .unwrap_or(1);
                let n_splits = choose_attn_splits(max_seq_end, batch);
                let mut b = KernelArgs::default();
                b.arg(q_ptr)
                    .arg(k_u8.device_ptr(stream).0)
                    .arg(k_sc.device_ptr(stream).0)
                    .arg(v_u8.device_ptr(stream).0)
                    .arg(v_sc.device_ptr(stream).0)
                    .arg(self.part_o.device_ptr(stream).0)
                    .arg(self.part_ml.device_ptr(stream).0)
                    .arg(pos_ptr)
                    .arg(off_ptr)
                    .arg(batch as u32)
                    .arg(self.cfg.num_attention_heads as u32)
                    .arg(self.cfg.num_key_value_heads as u32)
                    .arg(self.cfg.head_dim as u32)
                    .arg(self.cfg.attn_scale())
                    .arg(n_splits);
                // SAFETY: matches `mg_gqa_attn_nvfp4_splitk_batched`.
                unsafe {
                    b.launch(
                        stream,
                        &self.kernels.gqa_attn_nvfp4_splitk_batched,
                        lcfg(
                            (self.cfg.num_key_value_heads as u32, batch as u32, n_splits),
                            (128, 1, 1),
                        ),
                    )?;
                }
                let mut r = KernelArgs::default();
                r.arg(self.part_o.device_ptr(stream).0)
                    .arg(self.part_ml.device_ptr(stream).0)
                    .arg(g_ptr)
                    .arg(o_ptr)
                    .arg(batch as u32)
                    .arg(self.cfg.num_attention_heads as u32)
                    .arg(self.cfg.head_dim as u32)
                    .arg(n_splits)
                    .arg(1u32);
                // SAFETY: matches `mg_gqa_attn_splitk_reduce`.
                unsafe {
                    r.launch(
                        stream,
                        &self.kernels.gqa_attn_splitk_reduce,
                        lcfg(
                            (self.cfg.num_attention_heads as u32, batch as u32, 1),
                            (128, 1, 1),
                        ),
                    )?;
                }
            }
            _ => {
                for (bi, &slot) in slots.iter().enumerate() {
                    let pos0 = self.slots[slot].pos;
                    self.launch_layer_kv_attn_single(layer, is_swa, slot, pos0, 1, bi, q_w, kv_w)?;
                }
            }
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "commits packed target taps through DFlash-2 FC and 5 layer KV rings"
    )]
    fn commit_dflash_context(&mut self, pos0: usize, n_toks: usize) -> Result<()> {
        let Some(df) = self.dflash.as_mut() else {
            return Ok(());
        };
        let stream = self.gpu.stream();
        let h = df.cfg.hidden_size;

        // `df.packed_taps` already contains `[n_toks, 5 * h]` packed directly during forward.
        // Target scratch buffers (`normed`, `residual`, `q_buf`, `gate_buf`) are dead here and
        // reused for `fc` output, `ctx_hidden`, `ctx_k_tmp`, and `ctx_v_tmp`.
        let ctx_hidden_ptr = self.residual.device_ptr(stream).0;
        let key_tmp_ptr = self.q_buf.device_ptr(stream).0;
        let val_tmp_ptr = self.gate_buf.device_ptr(stream).0;

        let w4a4_ctx = self.use_w4a4 && n_toks > 1 && df.cfg.is_nvfp4;
        let aq_u8 = self.act_q_u8.device_ptr(stream).0;
        let aq_sc = self.act_q_sc.device_ptr(stream).0;
        let aq_out = self.act_q_outer.device_ptr(stream).0;
        if w4a4_ctx && let DflashLinear::Nvfp4(fc_l) = &df.fc {
            launch_quant_act_nvfp4(
                stream,
                &self.kernels.quant_act_nvfp4,
                df.packed_taps.device_ptr(stream).0,
                aq_u8,
                aq_sc,
                aq_out,
                n_toks,
                5 * h,
            )?;
            launch_nvfp4_w4a4_linear(
                stream,
                &self.kernels,
                aq_u8,
                aq_sc,
                aq_out,
                fc_l,
                self.normed.device_ptr(stream).0,
                n_toks,
            )?;
        } else {
            launch_dflash_linear(
                stream,
                &self.kernels,
                df.packed_taps.device_ptr(stream).0,
                &df.fc,
                self.normed.device_ptr(stream).0,
                n_toks,
            )?;
        }
        launch_rmsnorm(
            stream,
            &self.kernels.rmsnorm_bf16,
            self.normed.device_ptr(stream).0,
            df.hidden_norm.device_ptr(stream).0,
            ctx_hidden_ptr,
            df.cfg.rms_norm_eps,
            h as u32,
            n_toks as u32,
            0,
        )?;

        if w4a4_ctx {
            launch_quant_act_nvfp4(
                stream,
                &self.kernels.quant_act_nvfp4,
                ctx_hidden_ptr,
                aq_u8,
                aq_sc,
                aq_out,
                n_toks,
                h,
            )?;
        }

        for (l, lw) in df.layers.iter().enumerate() {
            if w4a4_ctx
                && let (DflashLinear::Nvfp4(kp), DflashLinear::Nvfp4(vp)) = (&lw.k_proj, &lw.v_proj)
            {
                launch_nvfp4_w4a4_linear(
                    stream,
                    &self.kernels,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    kp,
                    key_tmp_ptr,
                    n_toks,
                )?;
                launch_nvfp4_w4a4_linear(
                    stream,
                    &self.kernels,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    vp,
                    val_tmp_ptr,
                    n_toks,
                )?;
            } else {
                launch_dflash_linear(
                    stream,
                    &self.kernels,
                    ctx_hidden_ptr,
                    &lw.k_proj,
                    key_tmp_ptr,
                    n_toks,
                )?;
                launch_dflash_linear(
                    stream,
                    &self.kernels,
                    ctx_hidden_ptr,
                    &lw.v_proj,
                    val_tmp_ptr,
                    n_toks,
                )?;
            }
            let mut a = KernelArgs::default();
            a.arg(df.blk_q.device_ptr(stream).0)
                .arg(key_tmp_ptr)
                .arg(val_tmp_ptr)
                .arg(lw.q_norm.device_ptr(stream).0)
                .arg(lw.k_norm.device_ptr(stream).0)
                .arg(df.kv_k[l].device_ptr(stream).0)
                .arg(df.kv_v[l].device_ptr(stream).0)
                .arg(pos0 as u32)
                .arg(n_toks as u32)
                .arg(df.cfg.num_attention_heads as u32)
                .arg(df.cfg.num_key_value_heads as u32)
                .arg(df.cfg.head_dim as u32)
                .arg(df.cfg.rms_norm_eps)
                .arg(df.cfg.rope_theta)
                .arg(df.cfg.sliding_window as u32)
                .arg(0u32)
                .arg(1u32);
            // SAFETY: matches `mg_dflash_qk_norm_rope_kv_append`.
            unsafe {
                a.launch(
                    stream,
                    &self.kernels.dflash_qk_norm_rope_kv,
                    lcfg(
                        (df.cfg.num_key_value_heads as u32, n_toks as u32, 1),
                        (64, 1, 1),
                    ),
                )?;
            }
        }

        df.ctx_len = pos0 + n_toks;
        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "launches complete 5-layer DFlash-2 draft + lm_head + selector lattice on CUDA stream"
    )]
    fn run_dflash_draft_gpu(&mut self, anchor_tok: u32) -> Result<()> {
        let df = self.dflash.as_mut().expect("dflash present");
        let stream = self.gpu.stream();
        let b = df.cfg.block_size;
        let n_slots = df.cfg.num_draft_tokens();
        let h = df.cfg.hidden_size;
        let inter = df.cfg.intermediate_size;
        let vocab = self.cfg.vocab_size;

        let mut toks = vec![df.cfg.mask_token_id; b];
        toks[0] = anchor_tok;

        let norm_embed = std::env::var("SIPHON_DFLASH_NORM_EMBED").ok().as_deref() == Some("1");
        let apply_target_softcap =
            std::env::var("SIPHON_DFLASH_SOFTCAP").ok().as_deref() == Some("1");

        // 1. Host-resident target embed_tokens (RAW un-normed by default) -> upload BF16 into `df.blk_h`.
        let blk_embed_bytes = b * h * 2;
        self.weights.embed_tokens.dequant_rows_to_bf16_bytes(
            &toks,
            norm_embed,
            self.cfg.rms_norm_eps,
            &mut self.embed_staging[..blk_embed_bytes],
        )?;
        stream.memcpy_htod(&self.embed_staging[..blk_embed_bytes], &mut df.blk_h)?;

        let dflash_scale = 1.0_f32 / (df.cfg.head_dim as f32).sqrt();
        let n_blk_h = (b * h) as u32;
        let n_blk_inter = (b * inter) as u32;
        let w4a4_df = self.use_w4a4 && df.cfg.is_nvfp4;
        let aq_u8 = self.act_q_u8.device_ptr(stream).0;
        let aq_sc = self.act_q_sc.device_ptr(stream).0;
        let aq_out = self.act_q_outer.device_ptr(stream).0;

        for (l, lw) in df.layers.iter().enumerate() {
            launch_rmsnorm(
                stream,
                &self.kernels.rmsnorm_bf16,
                df.blk_h.device_ptr(stream).0,
                lw.input_norm.device_ptr(stream).0,
                df.blk_norm.device_ptr(stream).0,
                df.cfg.rms_norm_eps,
                h as u32,
                b as u32,
                0,
            )?;
            launch_bf16_gemm_small_n(
                stream,
                &self.kernels.gemm_bf16_small_n,
                df.blk_norm.device_ptr(stream).0,
                lw.attn_conv.kernel_projection.device_ptr(stream).0,
                df.blk_conv_delta.device_ptr(stream).0,
                b,
                lw.attn_conv.proj_out_dim,
                h,
            )?;
            launch_dflash_conv(
                stream,
                &self.kernels.dflash_conv_apply,
                df.blk_norm.device_ptr(stream).0,
                lw.attn_conv.base_kernel.device_ptr(stream).0,
                df.blk_conv_delta.device_ptr(stream).0,
                df.blk_conv_in.device_ptr(stream).0,
                b as u32,
                h as u32,
                df.cfg.conv_group_size as u32,
                0,
            )?;
            if w4a4_df
                && let (DflashLinear::Nvfp4(qp), DflashLinear::Nvfp4(kp), DflashLinear::Nvfp4(vp)) =
                    (&lw.q_proj, &lw.k_proj, &lw.v_proj)
            {
                launch_quant_act_nvfp4(
                    stream,
                    &self.kernels.quant_act_nvfp4,
                    df.blk_conv_in.device_ptr(stream).0,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    b,
                    h,
                )?;
                launch_nvfp4_w4a4_linear(
                    stream,
                    &self.kernels,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    qp,
                    df.blk_q.device_ptr(stream).0,
                    b,
                )?;
                launch_nvfp4_w4a4_linear(
                    stream,
                    &self.kernels,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    kp,
                    df.blk_k.device_ptr(stream).0,
                    b,
                )?;
                launch_nvfp4_w4a4_linear(
                    stream,
                    &self.kernels,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    vp,
                    df.blk_v.device_ptr(stream).0,
                    b,
                )?;
            } else if let (
                DflashLinear::Nvfp4(qp),
                DflashLinear::Nvfp4(kp),
                DflashLinear::Nvfp4(vp),
            ) = (&lw.q_proj, &lw.k_proj, &lw.v_proj)
            {
                launch_nvfp4_qkv(
                    stream,
                    &self.kernels,
                    df.blk_conv_in.device_ptr(stream).0,
                    qp,
                    kp,
                    vp,
                    df.blk_q.device_ptr(stream).0,
                    df.blk_k.device_ptr(stream).0,
                    df.blk_v.device_ptr(stream).0,
                    b,
                )?;
            } else {
                launch_dflash_linear(
                    stream,
                    &self.kernels,
                    df.blk_conv_in.device_ptr(stream).0,
                    &lw.q_proj,
                    df.blk_q.device_ptr(stream).0,
                    b,
                )?;
                launch_dflash_linear(
                    stream,
                    &self.kernels,
                    df.blk_conv_in.device_ptr(stream).0,
                    &lw.k_proj,
                    df.blk_k.device_ptr(stream).0,
                    b,
                )?;
                launch_dflash_linear(
                    stream,
                    &self.kernels,
                    df.blk_conv_in.device_ptr(stream).0,
                    &lw.v_proj,
                    df.blk_v.device_ptr(stream).0,
                    b,
                )?;
            }
            let mut qk = KernelArgs::default();
            qk.arg(df.blk_q.device_ptr(stream).0)
                .arg(df.blk_k.device_ptr(stream).0)
                .arg(df.blk_v.device_ptr(stream).0)
                .arg(lw.q_norm.device_ptr(stream).0)
                .arg(lw.k_norm.device_ptr(stream).0)
                .arg(df.kv_k[l].device_ptr(stream).0)
                .arg(df.kv_v[l].device_ptr(stream).0)
                .arg(df.ctx_len as u32)
                .arg(b as u32)
                .arg(df.cfg.num_attention_heads as u32)
                .arg(df.cfg.num_key_value_heads as u32)
                .arg(df.cfg.head_dim as u32)
                .arg(df.cfg.rms_norm_eps)
                .arg(df.cfg.rope_theta)
                .arg(df.cfg.sliding_window as u32)
                .arg(1u32)
                .arg(0u32);
            // SAFETY: matches `mg_dflash_qk_norm_rope_kv_append`.
            unsafe {
                qk.launch(
                    stream,
                    &self.kernels.dflash_qk_norm_rope_kv,
                    lcfg(
                        (
                            (df.cfg.num_attention_heads + df.cfg.num_key_value_heads) as u32,
                            b as u32,
                            1,
                        ),
                        (64, 1, 1),
                    ),
                )?;
            }
            let mut at = KernelArgs::default();
            at.arg(df.blk_q.device_ptr(stream).0)
                .arg(df.blk_k.device_ptr(stream).0)
                .arg(df.blk_v.device_ptr(stream).0)
                .arg(df.kv_k[l].device_ptr(stream).0)
                .arg(df.kv_v[l].device_ptr(stream).0)
                .arg(df.blk_attn_out.device_ptr(stream).0)
                .arg(df.ctx_len as u32)
                .arg(b as u32)
                .arg(df.cfg.num_attention_heads as u32)
                .arg(df.cfg.num_key_value_heads as u32)
                .arg(df.cfg.head_dim as u32)
                .arg(dflash_scale)
                .arg(df.cfg.sliding_window as u32)
                .arg(df.cfg.sliding_window as u32);
            // SAFETY: matches `mg_dflash_attn_bf16` (4-warp GQA Tensor Core).
            unsafe {
                at.launch(
                    stream,
                    &self.kernels.dflash_attn_bf16,
                    lcfg(
                        (df.cfg.num_key_value_heads as u32, b as u32, 1),
                        (128, 1, 1),
                    ),
                )?;
            }
            if w4a4_df && let DflashLinear::Nvfp4(op) = &lw.o_proj {
                launch_quant_act_nvfp4(
                    stream,
                    &self.kernels.quant_act_nvfp4,
                    df.blk_attn_out.device_ptr(stream).0,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    b,
                    op.in_dim,
                )?;
                launch_nvfp4_w4a4_linear(
                    stream,
                    &self.kernels,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    op,
                    df.blk_o_out.device_ptr(stream).0,
                    b,
                )?;
            } else {
                launch_dflash_linear(
                    stream,
                    &self.kernels,
                    df.blk_attn_out.device_ptr(stream).0,
                    &lw.o_proj,
                    df.blk_o_out.device_ptr(stream).0,
                    b,
                )?;
            }
            launch_dflash_conv(
                stream,
                &self.kernels.dflash_conv_apply,
                df.blk_o_out.device_ptr(stream).0,
                lw.attn_conv.base_kernel.device_ptr(stream).0,
                df.blk_conv_delta.device_ptr(stream).0,
                df.blk_conv_out.device_ptr(stream).0,
                b as u32,
                h as u32,
                df.cfg.conv_group_size as u32,
                1,
            )?;
            launch_add_inplace(
                stream,
                &self.kernels.add_inplace_bf16,
                df.blk_h.device_ptr(stream).0,
                df.blk_conv_out.device_ptr(stream).0,
                n_blk_h,
            )?;

            // MLP sublayer
            launch_rmsnorm(
                stream,
                &self.kernels.rmsnorm_bf16,
                df.blk_h.device_ptr(stream).0,
                lw.post_attn_norm.device_ptr(stream).0,
                df.blk_norm.device_ptr(stream).0,
                df.cfg.rms_norm_eps,
                h as u32,
                b as u32,
                0,
            )?;
            launch_bf16_gemm_small_n(
                stream,
                &self.kernels.gemm_bf16_small_n,
                df.blk_norm.device_ptr(stream).0,
                lw.mlp_conv.kernel_projection.device_ptr(stream).0,
                df.blk_conv_delta.device_ptr(stream).0,
                b,
                lw.mlp_conv.proj_out_dim,
                h,
            )?;
            launch_dflash_conv(
                stream,
                &self.kernels.dflash_conv_apply,
                df.blk_norm.device_ptr(stream).0,
                lw.mlp_conv.base_kernel.device_ptr(stream).0,
                df.blk_conv_delta.device_ptr(stream).0,
                df.blk_conv_in.device_ptr(stream).0,
                b as u32,
                h as u32,
                df.cfg.conv_group_size as u32,
                0,
            )?;
            if w4a4_df
                && let (DflashLinear::Nvfp4(gp), DflashLinear::Nvfp4(up), DflashLinear::Nvfp4(dp)) =
                    (&lw.mlp_gate, &lw.mlp_up, &lw.mlp_down)
            {
                launch_quant_act_nvfp4(
                    stream,
                    &self.kernels.quant_act_nvfp4,
                    df.blk_conv_in.device_ptr(stream).0,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    b,
                    h,
                )?;
                launch_nvfp4_w4a4_gate_up_swiglu(
                    stream,
                    &self.kernels,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    gp,
                    up,
                    df.blk_swiglu.device_ptr(stream).0,
                    b,
                )?;
                launch_quant_act_nvfp4(
                    stream,
                    &self.kernels.quant_act_nvfp4,
                    df.blk_swiglu.device_ptr(stream).0,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    b,
                    dp.in_dim,
                )?;
                launch_nvfp4_w4a4_linear(
                    stream,
                    &self.kernels,
                    aq_u8,
                    aq_sc,
                    aq_out,
                    dp,
                    df.blk_down.device_ptr(stream).0,
                    b,
                )?;
            } else {
                if let (DflashLinear::Nvfp4(gp), DflashLinear::Nvfp4(up)) =
                    (&lw.mlp_gate, &lw.mlp_up)
                {
                    launch_nvfp4_gate_up_swiglu(
                        stream,
                        &self.kernels,
                        df.blk_conv_in.device_ptr(stream).0,
                        gp,
                        up,
                        df.blk_swiglu.device_ptr(stream).0,
                        b,
                    )?;
                } else {
                    launch_dflash_linear(
                        stream,
                        &self.kernels,
                        df.blk_conv_in.device_ptr(stream).0,
                        &lw.mlp_gate,
                        df.blk_gate.device_ptr(stream).0,
                        b,
                    )?;
                    launch_dflash_linear(
                        stream,
                        &self.kernels,
                        df.blk_conv_in.device_ptr(stream).0,
                        &lw.mlp_up,
                        df.blk_up.device_ptr(stream).0,
                        b,
                    )?;
                    let mut sw = KernelArgs::default();
                    sw.arg(df.blk_gate.device_ptr(stream).0)
                        .arg(df.blk_up.device_ptr(stream).0)
                        .arg(df.blk_swiglu.device_ptr(stream).0)
                        .arg(n_blk_inter);
                    // SAFETY: matches `mg_swiglu_bf16`.
                    unsafe {
                        sw.launch(
                            stream,
                            &self.kernels.swiglu_bf16,
                            lcfg((n_blk_inter.div_ceil(256), 1, 1), (256, 1, 1)),
                        )?;
                    }
                }
                launch_dflash_linear(
                    stream,
                    &self.kernels,
                    df.blk_swiglu.device_ptr(stream).0,
                    &lw.mlp_down,
                    df.blk_down.device_ptr(stream).0,
                    b,
                )?;
            }
            launch_dflash_conv(
                stream,
                &self.kernels.dflash_conv_apply,
                df.blk_down.device_ptr(stream).0,
                lw.mlp_conv.base_kernel.device_ptr(stream).0,
                df.blk_conv_delta.device_ptr(stream).0,
                df.blk_conv_out.device_ptr(stream).0,
                b as u32,
                h as u32,
                df.cfg.conv_group_size as u32,
                1,
            )?;
            launch_add_inplace(
                stream,
                &self.kernels.add_inplace_bf16,
                df.blk_h.device_ptr(stream).0,
                df.blk_conv_out.device_ptr(stream).0,
                n_blk_h,
            )?;
        }

        // 3. Final norm on rows 1..b -> target lm_head -> top-16 -> selector lattice
        let mask_row_byte_off = (h * 2) as u64;
        launch_rmsnorm(
            stream,
            &self.kernels.rmsnorm_bf16,
            df.blk_h.device_ptr(stream).0 + mask_row_byte_off,
            df.final_norm.device_ptr(stream).0,
            df.blk_norm.device_ptr(stream).0,
            df.cfg.rms_norm_eps,
            h as u32,
            n_slots as u32,
            0,
        )?;
        let (out_mul, softcap) = if apply_target_softcap {
            (self.cfg.output_multiplier, self.cfg.final_logit_softcapping)
        } else {
            (df.cfg.output_multiplier, df.cfg.final_logit_softcapping)
        };
        if self.lm_head_w4a4 {
            launch_quant_act_nvfp4(
                stream,
                &self.kernels.quant_act_nvfp4,
                df.blk_norm.device_ptr(stream).0,
                aq_u8,
                aq_sc,
                aq_out,
                n_slots,
                h,
            )?;
            let mut lm = KernelArgs::default();
            lm.arg(aq_u8)
                .arg(aq_sc)
                .arg(aq_out)
                .arg(self.weights.lm_head.w_u8.device_ptr(stream).0)
                .arg(self.weights.lm_head.sc_u8.device_ptr(stream).0)
                .arg(self.logits.device_ptr(stream).0)
                .arg(self.weights.lm_head.gs2)
                .arg(out_mul)
                .arg(softcap)
                .arg(n_slots as u32)
                .arg(vocab as u32)
                .arg(h as u32);
            // SAFETY: matches `mg_lm_head_nvfp4_w4a4_f32`.
            unsafe {
                lm.launch(
                    stream,
                    &self.kernels.lm_head_nvfp4_w4a4,
                    lcfg(
                        (
                            (vocab as u32).div_ceil(32),
                            (n_slots as u32).div_ceil(16),
                            1,
                        ),
                        (128, 1, 1),
                    ),
                )?;
            }
        } else {
            let mut lm = KernelArgs::default();
            lm.arg(df.blk_norm.device_ptr(stream).0)
                .arg(self.weights.lm_head.w_u8.device_ptr(stream).0)
                .arg(self.weights.lm_head.sc_u8.device_ptr(stream).0)
                .arg(self.logits.device_ptr(stream).0)
                .arg(self.weights.lm_head.gs2)
                .arg(out_mul)
                .arg(softcap)
                .arg(n_slots as u32)
                .arg(vocab as u32)
                .arg(h as u32);
            // SAFETY: matches `mg_lm_head_nvfp4_f32` (64t for M>1 k256 Split-K).
            unsafe {
                lm.launch(
                    stream,
                    &self.kernels.lm_head_nvfp4,
                    lcfg(
                        (
                            (vocab as u32).div_ceil(16),
                            (n_slots as u32).div_ceil(16),
                            1,
                        ),
                        (64, 1, 1),
                    ),
                )?;
            }
        }
        let mut tk = KernelArgs::default();
        tk.arg(self.logits.device_ptr(stream).0)
            .arg(df.top_ids.device_ptr(stream).0)
            .arg(df.top_vals.device_ptr(stream).0)
            .arg(n_slots as u32)
            .arg(vocab as u32)
            .arg(df.cfg.selector_top_k as u32);
        // SAFETY: matches `mg_dflash_topk_vocab`.
        unsafe {
            tk.launch(
                stream,
                &self.kernels.dflash_topk_vocab,
                lcfg((n_slots as u32, 1, 1), (256, 1, 1)),
            )?;
        }
        launch_bf16_gemm_small_n(
            stream,
            &self.kernels.gemm_bf16_small_n,
            df.blk_norm.device_ptr(stream).0,
            df.sel_hidden_proj.device_ptr(stream).0,
            df.h_proj.device_ptr(stream).0,
            n_slots,
            df.cfg.selector_rank,
            h,
        )?;
        Ok(())
    }
}

impl BatchModel for MuseGlimmerCudaModel {
    type Sampling = SamplingParams;

    fn name(&self) -> &'static str {
        "muse_glimmer"
    }

    fn max_batch(&self) -> usize {
        self.max_batch
    }

    fn capacity(&self) -> usize {
        self.capacity
    }

    fn has_spec(&self) -> bool {
        self.dflash.is_some()
    }

    fn make_sampling(&self, sampling: SamplingParams) -> Result<Self::Sampling> {
        Ok(sampling)
    }

    fn prefill_slot(
        &mut self,
        slot: usize,
        prompt: &[u32],
        sampling: Self::Sampling,
    ) -> Result<u32> {
        Ok(self
            .prefill_slot_cached(slot, prompt, prompt, &[], &[], sampling)?
            .first_token)
    }

    fn prefill_slot_multimodal(
        &mut self,
        slot: usize,
        prompt: &[u32],
        media: &[BatchMedia<'_>],
        sampling: Self::Sampling,
    ) -> Result<(u32, f64, usize)> {
        let res = self.prefill_slot_cached(slot, prompt, prompt, media, &[], sampling)?;
        Ok((res.first_token, res.vision_seconds, res.vision_cached))
    }

    fn prefill_slot_cached(
        &mut self,
        slot: usize,
        prompt: &[u32],
        key: &[u32],
        media: &[BatchMedia<'_>],
        save_points: &[usize],
        sampling: Self::Sampling,
    ) -> Result<BatchPrefillResult> {
        ensure!(
            slot < self.max_batch,
            "slot {slot} out of bounds (max_batch={})",
            self.max_batch
        );
        self.slots[slot].rng_state = sampling.seed;
        let image_refs: Vec<(usize, &PreparedImage)> =
            media.iter().map(|m| (m.offset, m.image)).collect();
        let (logits, cached_tokens, vision_seconds, vision_cached) =
            self.prefill_slot_cached_internal(slot, prompt, key, &image_refs, save_points)?;
        let first_token = sample_logits_host(&logits, &sampling, &mut self.slots[slot].rng_state);
        Ok(BatchPrefillResult {
            first_token,
            cached_tokens,
            vision_seconds,
            vision_cached,
        })
    }

    fn slot_position(&self, slot: usize) -> usize {
        self.slots.get(slot).map_or(0, |s| s.pos)
    }

    fn spec_step_slot0(
        &mut self,
        token: u32,
        max_remaining: usize,
        sampling: Self::Sampling,
    ) -> Result<SpecStepOutput> {
        if max_remaining <= 1 || self.dflash.is_none() {
            let toks = self.step_batch_tokens(&[0], &[token], &[sampling])?;
            return Ok(SpecStepOutput {
                tokens: toks,
                drafted: 0,
            });
        }
        let mut rng = self.slots[0].rng_state;
        let round = self.step_dflash2(token, &sampling, &mut rng)?;
        self.slots[0].rng_state = rng;
        Ok(SpecStepOutput {
            tokens: round.emitted,
            drafted: round.proposed_drafts,
        })
    }

    fn step_batch(
        &mut self,
        slots: &[usize],
        tokens: &[u32],
        samplings: &[Self::Sampling],
    ) -> Result<Vec<u32>> {
        self.step_batch_tokens(slots, tokens, samplings)
    }

    fn can_admit(&self, slot: usize, prompt_tokens: usize) -> bool {
        self.can_admit_slot(slot, prompt_tokens)
    }

    fn release_slot(&mut self, slot: usize) {
        if let Some(s) = self.slots.get_mut(slot) {
            s.active = false;
        }
    }
}

const fn lcfg(grid_dim: (u32, u32, u32), block_dim: (u32, u32, u32)) -> LaunchConfig {
    LaunchConfig {
        grid_dim,
        block_dim,
        shared_mem_bytes: 0,
    }
}

const fn choose_attn_splits(seq_end: usize, n_toks: usize) -> u32 {
    if seq_end <= 512 {
        return 1;
    }
    let max_fit = (MAX_MG_ATTN_PART_SLOTS / n_toks) as u32;
    let max_fit = if max_fit == 0 {
        1
    } else if max_fit > 64 {
        64
    } else {
        max_fit
    };
    let desired = if n_toks >= 128 {
        if seq_end >= 32_768 { 2 } else { 1 }
    } else if seq_end <= 2048 {
        4
    } else if seq_end <= 8192 {
        8
    } else if seq_end <= 32_768 {
        16
    } else if seq_end <= 131_072 {
        32
    } else {
        64
    };
    if desired < max_fit { desired } else { max_fit }
}

#[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
fn launch_rmsnorm(
    stream: &CudaStream,
    func: &CudaFunction,
    x: u64,
    w: u64,
    y: u64,
    eps: f32,
    dim: u32,
    rows: u32,
    plus_one: u32,
) -> Result<()> {
    let mut a = KernelArgs::default();
    a.arg(x)
        .arg(w)
        .arg(y)
        .arg(eps)
        .arg(dim)
        .arg(rows)
        .arg(plus_one);
    // SAFETY: matches `mg_rmsnorm_bf16`.
    unsafe { a.launch(stream, func, lcfg((rows, 1, 1), (256, 1, 1))) }
}

#[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
fn launch_post_norm_add_rmsnorm(
    stream: &CudaStream,
    func: &CudaFunction,
    residual: u64,
    sub_out: u64,
    w_post: u64,
    w_next: u64,
    out_normed: u64,
    post_eps: f32,
    next_eps: f32,
    dim: u32,
    rows: u32,
    do_next: u32,
) -> Result<()> {
    let mut a = KernelArgs::default();
    a.arg(residual)
        .arg(sub_out)
        .arg(w_post)
        .arg(w_next)
        .arg(out_normed)
        .arg(post_eps)
        .arg(next_eps)
        .arg(dim)
        .arg(rows)
        .arg(do_next);
    // SAFETY: matches `mg_post_norm_add_rmsnorm_bf16`.
    unsafe { a.launch(stream, func, lcfg((rows, 1, 1), (256, 1, 1))) }
}

#[expect(
    clippy::many_single_char_names,
    reason = "standard linear (x, w, y, m) parameters"
)]
fn launch_nvfp4_linear(
    stream: &CudaStream,
    kernels: &MgKernels,
    x: u64,
    w: &Nvfp4Linear,
    y: u64,
    m: usize,
) -> Result<()> {
    let mut a = KernelArgs::default();
    if m == 1 {
        a.arg(x)
            .arg(w.w_u8.device_ptr(stream).0)
            .arg(w.sc_u8.device_ptr(stream).0)
            .arg(y)
            .arg(w.gs2)
            .arg(w.out_dim as u32)
            .arg(w.in_dim as u32);
        // SAFETY: matches `mg_gemv_nvfp4_bf16`.
        unsafe {
            a.launch(
                stream,
                &kernels.gemv_nvfp4,
                lcfg(((w.out_dim as u32).div_ceil(8), 1, 1), (128, 1, 1)),
            )
        }
    } else if m >= 32 {
        a.arg(x)
            .arg(w.w_u8.device_ptr(stream).0)
            .arg(w.sc_u8.device_ptr(stream).0)
            .arg(y)
            .arg(w.gs2)
            .arg(m as u32)
            .arg(w.out_dim as u32)
            .arg(w.in_dim as u32);
        // SAFETY: matches `mg_gemm_nvfp4_prefill_bf16` (BM=64, BN=64, 128t).
        unsafe {
            a.launch(
                stream,
                &kernels.gemm_nvfp4_prefill,
                lcfg(
                    ((w.out_dim as u32).div_ceil(64), (m as u32).div_ceil(64), 1),
                    (128, 1, 1),
                ),
            )
        }
    } else {
        a.arg(x)
            .arg(w.w_u8.device_ptr(stream).0)
            .arg(w.sc_u8.device_ptr(stream).0)
            .arg(y)
            .arg(w.gs2)
            .arg(m as u32)
            .arg(w.out_dim as u32)
            .arg(w.in_dim as u32);
        // SAFETY: matches `mg_gemm_nvfp4_bf16`.
        unsafe {
            a.launch(
                stream,
                &kernels.gemm_nvfp4,
                lcfg(
                    ((w.out_dim as u32).div_ceil(16), (m as u32).div_ceil(16), 1),
                    (128, 1, 1),
                ),
            )
        }
    }
}

#[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
fn launch_quant_act_nvfp4(
    stream: &CudaStream,
    func: &CudaFunction,
    x: u64,
    x_u8: u64,
    x_sc: u64,
    x_outer: u64,
    m: usize,
    k: usize,
) -> Result<()> {
    let mut a = KernelArgs::default();
    a.arg(x)
        .arg(x_u8)
        .arg(x_sc)
        .arg(x_outer)
        .arg(m as u32)
        .arg(k as u32);
    // SAFETY: matches `mg_quant_act_nvfp4`.
    unsafe { a.launch(stream, func, lcfg((m as u32, 1, 1), (256, 1, 1))) }
}

#[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
fn launch_nvfp4_w4a4_linear(
    stream: &CudaStream,
    kernels: &MgKernels,
    x_u8: u64,
    x_sc: u64,
    x_outer: u64,
    w: &Nvfp4Linear,
    y: u64,
    m: usize,
) -> Result<()> {
    let mut a = KernelArgs::default();
    a.arg(x_u8)
        .arg(x_sc)
        .arg(x_outer)
        .arg(w.w_u8.device_ptr(stream).0)
        .arg(w.sc_u8.device_ptr(stream).0)
        .arg(y)
        .arg(w.gs2)
        .arg(m as u32)
        .arg(w.out_dim as u32)
        .arg(w.in_dim as u32);
    if m >= 32 {
        // SAFETY: matches `mg_gemm_nvfp4_w4a4_prefill_bf16` (BM=128, BN=128, BK=128, 256t).
        unsafe {
            a.launch(
                stream,
                &kernels.gemm_nvfp4_w4a4_prefill,
                lcfg(
                    (
                        (w.out_dim as u32).div_ceil(128),
                        (m as u32).div_ceil(128),
                        1,
                    ),
                    (256, 1, 1),
                ),
            )
        }
    } else {
        // SAFETY: matches `mg_gemm_nvfp4_w4a4_bf16`.
        unsafe {
            a.launch(
                stream,
                &kernels.gemm_nvfp4_w4a4,
                lcfg(
                    ((w.out_dim as u32).div_ceil(32), (m as u32).div_ceil(16), 1),
                    (128, 1, 1),
                ),
            )
        }
    }
}

#[expect(clippy::too_many_arguments, reason = "fused 4-way Q/K/V/Gate ABI")]
fn launch_nvfp4_qkvg_gemv(
    stream: &CudaStream,
    kernels: &MgKernels,
    x: u64,
    wq: &Nvfp4Linear,
    wk: &Nvfp4Linear,
    wv: &Nvfp4Linear,
    wg: &Nvfp4Linear,
    yq: u64,
    yk: u64,
    yv: u64,
    yg: u64,
) -> Result<()> {
    let n_q = wq.out_dim as u32;
    let n_kv = wk.out_dim as u32;
    let total_blks = n_q.div_ceil(8) * 2 + n_kv.div_ceil(8) * 2;
    let mut a = KernelArgs::default();
    a.arg(x)
        .arg(wq.w_u8.device_ptr(stream).0)
        .arg(wq.sc_u8.device_ptr(stream).0)
        .arg(wk.w_u8.device_ptr(stream).0)
        .arg(wk.sc_u8.device_ptr(stream).0)
        .arg(wv.w_u8.device_ptr(stream).0)
        .arg(wv.sc_u8.device_ptr(stream).0)
        .arg(wg.w_u8.device_ptr(stream).0)
        .arg(wg.sc_u8.device_ptr(stream).0)
        .arg(yq)
        .arg(yk)
        .arg(yv)
        .arg(yg)
        .arg(wq.gs2)
        .arg(wk.gs2)
        .arg(wv.gs2)
        .arg(wg.gs2)
        .arg(n_q)
        .arg(n_kv)
        .arg(wq.in_dim as u32);
    // SAFETY: matches `mg_gemv_nvfp4_qkvg_bf16`.
    unsafe {
        a.launch(
            stream,
            &kernels.gemv_nvfp4_qkvg,
            lcfg((total_blks, 1, 1), (128, 1, 1)),
        )
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "fused 4-way W4A16 Q/K/V/Gate ABI"
)]
fn launch_nvfp4_qkvg(
    stream: &CudaStream,
    kernels: &MgKernels,
    x: u64,
    wq: &Nvfp4Linear,
    wk: &Nvfp4Linear,
    wv: &Nvfp4Linear,
    wg: &Nvfp4Linear,
    yq: u64,
    yk: u64,
    yv: u64,
    yg: u64,
    m: usize,
) -> Result<()> {
    let n_q = wq.out_dim as u32;
    let n_kv = wk.out_dim as u32;
    let total_blks = (n_q * 2 + n_kv * 2).div_ceil(16);
    let mut a = KernelArgs::default();
    a.arg(x)
        .arg(wq.w_u8.device_ptr(stream).0)
        .arg(wq.sc_u8.device_ptr(stream).0)
        .arg(wk.w_u8.device_ptr(stream).0)
        .arg(wk.sc_u8.device_ptr(stream).0)
        .arg(wv.w_u8.device_ptr(stream).0)
        .arg(wv.sc_u8.device_ptr(stream).0)
        .arg(wg.w_u8.device_ptr(stream).0)
        .arg(wg.sc_u8.device_ptr(stream).0)
        .arg(yq)
        .arg(yk)
        .arg(yv)
        .arg(yg)
        .arg(wq.gs2)
        .arg(wk.gs2)
        .arg(wv.gs2)
        .arg(wg.gs2)
        .arg(m as u32)
        .arg(n_q)
        .arg(n_kv)
        .arg(wq.in_dim as u32);
    if m >= 32 {
        let prefill_blks = n_q.div_ceil(64) * 2 + n_kv.div_ceil(64) * 2;
        // SAFETY: matches `mg_gemm_nvfp4_prefill_qkvg_bf16` (BM=64, BN=64, 128t).
        unsafe {
            a.launch(
                stream,
                &kernels.gemm_nvfp4_prefill_qkvg,
                lcfg((prefill_blks, (m as u32).div_ceil(64), 1), (128, 1, 1)),
            )
        }
    } else {
        // SAFETY: matches `mg_gemm_nvfp4_qkvg_bf16` (2-warp 64t k256 Split-K).
        unsafe {
            a.launch(
                stream,
                &kernels.gemm_nvfp4_qkvg,
                lcfg((total_blks, (m as u32).div_ceil(16), 1), (64, 1, 1)),
            )
        }
    }
}

#[expect(clippy::too_many_arguments, reason = "fused 3-way W4A16 Q/K/V ABI")]
fn launch_nvfp4_qkv(
    stream: &CudaStream,
    kernels: &MgKernels,
    x: u64,
    wq: &Nvfp4Linear,
    wk: &Nvfp4Linear,
    wv: &Nvfp4Linear,
    yq: u64,
    yk: u64,
    yv: u64,
    m: usize,
) -> Result<()> {
    let n_q = wq.out_dim as u32;
    let n_kv = wk.out_dim as u32;
    let total_blks = (n_q + n_kv * 2).div_ceil(16);
    let mut a = KernelArgs::default();
    a.arg(x)
        .arg(wq.w_u8.device_ptr(stream).0)
        .arg(wq.sc_u8.device_ptr(stream).0)
        .arg(wk.w_u8.device_ptr(stream).0)
        .arg(wk.sc_u8.device_ptr(stream).0)
        .arg(wv.w_u8.device_ptr(stream).0)
        .arg(wv.sc_u8.device_ptr(stream).0)
        .arg(wq.w_u8.device_ptr(stream).0)
        .arg(wq.sc_u8.device_ptr(stream).0)
        .arg(yq)
        .arg(yk)
        .arg(yv)
        .arg(yq)
        .arg(wq.gs2)
        .arg(wk.gs2)
        .arg(wv.gs2)
        .arg(wq.gs2)
        .arg(m as u32)
        .arg(n_q)
        .arg(n_kv)
        .arg(wq.in_dim as u32);
    // SAFETY: matches `mg_gemm_nvfp4_qkvg_bf16`; grid.x covers only [0..n_q + 2*n_kv).
    unsafe {
        a.launch(
            stream,
            &kernels.gemm_nvfp4_qkvg,
            lcfg((total_blks, (m as u32).div_ceil(16), 1), (64, 1, 1)),
        )
    }
}

#[expect(clippy::too_many_arguments, reason = "fused 4-way W4A4 Q/K/V/Gate ABI")]
fn launch_nvfp4_w4a4_qkvg(
    stream: &CudaStream,
    kernels: &MgKernels,
    x_u8: u64,
    x_sc: u64,
    x_outer: u64,
    wq: &Nvfp4Linear,
    wk: &Nvfp4Linear,
    wv: &Nvfp4Linear,
    wg: &Nvfp4Linear,
    yq: u64,
    yk: u64,
    yv: u64,
    yg: u64,
    m: usize,
) -> Result<()> {
    let n_q = wq.out_dim as u32;
    let n_kv = wk.out_dim as u32;
    let total_blks = n_q.div_ceil(32) * 2 + n_kv.div_ceil(32) * 2;
    let mut a = KernelArgs::default();
    a.arg(x_u8)
        .arg(x_sc)
        .arg(x_outer)
        .arg(wq.w_u8.device_ptr(stream).0)
        .arg(wq.sc_u8.device_ptr(stream).0)
        .arg(wk.w_u8.device_ptr(stream).0)
        .arg(wk.sc_u8.device_ptr(stream).0)
        .arg(wv.w_u8.device_ptr(stream).0)
        .arg(wv.sc_u8.device_ptr(stream).0)
        .arg(wg.w_u8.device_ptr(stream).0)
        .arg(wg.sc_u8.device_ptr(stream).0)
        .arg(yq)
        .arg(yk)
        .arg(yv)
        .arg(yg)
        .arg(wq.gs2)
        .arg(wk.gs2)
        .arg(wv.gs2)
        .arg(wg.gs2)
        .arg(m as u32)
        .arg(n_q)
        .arg(n_kv)
        .arg(wq.in_dim as u32);
    if m >= 32 {
        let prefill_blks = n_q.div_ceil(128) * 2 + n_kv.div_ceil(128) * 2;
        // SAFETY: matches `mg_gemm_nvfp4_w4a4_prefill_qkvg_bf16` (BM=128, BN=128, BK=128, 256t).
        unsafe {
            a.launch(
                stream,
                &kernels.gemm_nvfp4_w4a4_prefill_qkvg,
                lcfg((prefill_blks, (m as u32).div_ceil(128), 1), (256, 1, 1)),
            )
        }
    } else {
        // SAFETY: matches `mg_gemm_nvfp4_w4a4_qkvg_bf16`.
        unsafe {
            a.launch(
                stream,
                &kernels.gemm_nvfp4_w4a4_qkvg,
                lcfg((total_blks, (m as u32).div_ceil(16), 1), (128, 1, 1)),
            )
        }
    }
}

fn launch_nvfp4_gate_up_swiglu(
    stream: &CudaStream,
    kernels: &MgKernels,
    x: u64,
    w_gate: &Nvfp4Linear,
    w_up: &Nvfp4Linear,
    y: u64,
    m: usize,
) -> Result<()> {
    let mut a = KernelArgs::default();
    if m == 1 {
        a.arg(x)
            .arg(w_gate.w_u8.device_ptr(stream).0)
            .arg(w_gate.sc_u8.device_ptr(stream).0)
            .arg(w_up.w_u8.device_ptr(stream).0)
            .arg(w_up.sc_u8.device_ptr(stream).0)
            .arg(y)
            .arg(w_gate.gs2)
            .arg(w_up.gs2)
            .arg(w_gate.out_dim as u32)
            .arg(w_gate.in_dim as u32);
        // SAFETY: matches `mg_gemv_nvfp4_gate_up_swiglu_bf16`.
        unsafe {
            a.launch(
                stream,
                &kernels.gemv_nvfp4_gate_up_swiglu,
                lcfg(((w_gate.out_dim as u32).div_ceil(4), 1, 1), (128, 1, 1)),
            )
        }
    } else if m >= 32 {
        a.arg(x)
            .arg(w_gate.w_u8.device_ptr(stream).0)
            .arg(w_gate.sc_u8.device_ptr(stream).0)
            .arg(w_up.w_u8.device_ptr(stream).0)
            .arg(w_up.sc_u8.device_ptr(stream).0)
            .arg(y)
            .arg(w_gate.gs2)
            .arg(w_up.gs2)
            .arg(m as u32)
            .arg(w_gate.out_dim as u32)
            .arg(w_gate.in_dim as u32);
        // SAFETY: matches `mg_gemm_nvfp4_prefill_gate_up_swiglu_bf16` (BM=64, BN=64, 256t).
        unsafe {
            a.launch(
                stream,
                &kernels.gemm_nvfp4_prefill_gate_up_swiglu,
                lcfg(
                    (
                        (w_gate.out_dim as u32).div_ceil(64),
                        (m as u32).div_ceil(64),
                        1,
                    ),
                    (256, 1, 1),
                ),
            )
        }
    } else {
        a.arg(x)
            .arg(w_gate.w_u8.device_ptr(stream).0)
            .arg(w_gate.sc_u8.device_ptr(stream).0)
            .arg(w_up.w_u8.device_ptr(stream).0)
            .arg(w_up.sc_u8.device_ptr(stream).0)
            .arg(y)
            .arg(w_gate.gs2)
            .arg(w_up.gs2)
            .arg(m as u32)
            .arg(w_gate.out_dim as u32)
            .arg(w_gate.in_dim as u32);
        // SAFETY: matches `mg_gemm_nvfp4_gate_up_swiglu_bf16`.
        unsafe {
            a.launch(
                stream,
                &kernels.gemm_nvfp4_gate_up_swiglu,
                lcfg(
                    (
                        (w_gate.out_dim as u32).div_ceil(16),
                        (m as u32).div_ceil(16),
                        1,
                    ),
                    (128, 1, 1),
                ),
            )
        }
    }
}

#[expect(clippy::too_many_arguments, reason = "fused W4A4 gate+up+SwiGLU ABI")]
fn launch_nvfp4_w4a4_gate_up_swiglu(
    stream: &CudaStream,
    kernels: &MgKernels,
    x_u8: u64,
    x_sc: u64,
    x_outer: u64,
    w_gate: &Nvfp4Linear,
    w_up: &Nvfp4Linear,
    y: u64,
    m: usize,
) -> Result<()> {
    let mut a = KernelArgs::default();
    a.arg(x_u8)
        .arg(x_sc)
        .arg(x_outer)
        .arg(w_gate.w_u8.device_ptr(stream).0)
        .arg(w_gate.sc_u8.device_ptr(stream).0)
        .arg(w_up.w_u8.device_ptr(stream).0)
        .arg(w_up.sc_u8.device_ptr(stream).0)
        .arg(y)
        .arg(w_gate.gs2)
        .arg(w_up.gs2)
        .arg(m as u32)
        .arg(w_gate.out_dim as u32)
        .arg(w_gate.in_dim as u32);
    if m >= 32 {
        // SAFETY: matches `mg_gemm_nvfp4_w4a4_prefill_gate_up_swiglu_bf16` (BM=128, BN=64, BK=128, 256t).
        unsafe {
            a.launch(
                stream,
                &kernels.gemm_nvfp4_w4a4_prefill_gate_up_swiglu,
                lcfg(
                    (
                        (w_gate.out_dim as u32).div_ceil(64),
                        (m as u32).div_ceil(128),
                        1,
                    ),
                    (256, 1, 1),
                ),
            )
        }
    } else {
        // SAFETY: matches `mg_gemm_nvfp4_w4a4_gate_up_swiglu_bf16`.
        unsafe {
            a.launch(
                stream,
                &kernels.gemm_nvfp4_w4a4_gate_up_swiglu,
                lcfg(
                    (
                        (w_gate.out_dim as u32).div_ceil(32),
                        (m as u32).div_ceil(16),
                        1,
                    ),
                    (128, 1, 1),
                ),
            )
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::many_single_char_names,
    reason = "kernel ABI parameters"
)]
fn launch_bf16_gemm_small_n(
    stream: &CudaStream,
    func: &CudaFunction,
    x: u64,
    w: u64,
    y: u64,
    m: usize,
    n: usize,
    k: usize,
) -> Result<()> {
    let mut a = KernelArgs::default();
    a.arg(x)
        .arg(w)
        .arg(y)
        .arg(m as u32)
        .arg(n as u32)
        .arg(k as u32);
    // SAFETY: matches `mg_gemm_bf16_small_n` (BM=2, BN=4, 8-warp K-reduction, 256t).
    unsafe {
        a.launch(
            stream,
            func,
            lcfg(
                ((n as u32).div_ceil(4), (m as u32).div_ceil(2), 1),
                (256, 1, 1),
            ),
        )
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::many_single_char_names,
    reason = "kernel ABI parameters"
)]
fn launch_bf16_gemm(
    stream: &CudaStream,
    func: &CudaFunction,
    x: u64,
    w: u64,
    y: u64,
    m: usize,
    n: usize,
    k: usize,
) -> Result<()> {
    let (grid_x, grid_y) = if m == 1 {
        ((n as u32).div_ceil(4), 1)
    } else {
        ((n as u32).div_ceil(16), (m as u32).div_ceil(16))
    };
    let mut a = KernelArgs::default();
    a.arg(x)
        .arg(w)
        .arg(y)
        .arg(m as u32)
        .arg(n as u32)
        .arg(k as u32);
    // SAFETY: matches `mg_gemm_bf16`.
    unsafe { a.launch(stream, func, lcfg((grid_x, grid_y, 1), (128, 1, 1))) }
}

#[expect(
    clippy::many_single_char_names,
    reason = "standard linear (x, w, y, m) parameters"
)]
fn launch_dflash_linear(
    stream: &CudaStream,
    kernels: &MgKernels,
    x: u64,
    w: &DflashLinear,
    y: u64,
    m: usize,
) -> Result<()> {
    match w {
        DflashLinear::Nvfp4(l) => launch_nvfp4_linear(stream, kernels, x, l, y, m),
        DflashLinear::Bf16 {
            w: buf,
            out_dim,
            in_dim,
        } => launch_bf16_gemm(
            stream,
            &kernels.gemm_bf16,
            x,
            buf.device_ptr(stream).0,
            y,
            m,
            *out_dim,
            *in_dim,
        ),
    }
}

#[expect(clippy::too_many_arguments, reason = "kernel ABI parameters")]
fn launch_dflash_conv(
    stream: &CudaStream,
    func: &CudaFunction,
    x: u64,
    base_k: u64,
    delta: u64,
    y: u64,
    block_len: u32,
    hidden: u32,
    group_size: u32,
    side: u32,
) -> Result<()> {
    let mut a = KernelArgs::default();
    a.arg(x)
        .arg(base_k)
        .arg(delta)
        .arg(y)
        .arg(block_len)
        .arg(hidden)
        .arg(group_size)
        .arg(side);
    // SAFETY: matches `mg_dflash_conv_apply`.
    unsafe {
        a.launch(
            stream,
            func,
            lcfg((hidden.div_ceil(256), block_len, 1), (256, 1, 1)),
        )
    }
}

fn launch_add_inplace(
    stream: &CudaStream,
    func: &CudaFunction,
    a_ptr: u64,
    b_ptr: u64,
    n_elems: u32,
) -> Result<()> {
    let mut a = KernelArgs::default();
    a.arg(a_ptr).arg(b_ptr).arg(n_elems);
    // SAFETY: matches `mg_add_inplace_bf16`.
    unsafe {
        a.launch(
            stream,
            func,
            lcfg((n_elems.div_ceil(256), 1, 1), (256, 1, 1)),
        )
    }
}

fn load_bf16_host_u16(ckpt: &Checkpoint, name: &str, expected_shape: &[usize]) -> Result<Vec<u16>> {
    let entry = ckpt
        .get(name)
        .with_context(|| format!("missing tensor `{name}`"))?;
    ensure!(
        entry.dtype == Dtype::BF16,
        "expected BF16 for `{name}`, got {:?}",
        entry.dtype
    );
    ensure!(
        entry.shape == expected_shape,
        "shape mismatch for `{name}`: got {:?}, expected {expected_shape:?}",
        entry.shape
    );
    Ok(ckpt
        .bytes(entry)
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| u16::from_le_bytes(*c))
        .collect())
}

fn load_nvfp4_host(
    ckpt: &Checkpoint,
    prefix: &str,
    vocab_size: usize,
    hidden_size: usize,
) -> Result<HostNvfp4Table> {
    let weight_name = format!("{prefix}.weight");
    let scale_name = format!("{prefix}.weight_scale");
    let global_scale_name = format!("{prefix}.weight_scale_2");

    let weight_entry = ckpt
        .get(&weight_name)
        .with_context(|| format!("missing `{weight_name}`"))?;
    let scale_entry = ckpt
        .get(&scale_name)
        .with_context(|| format!("missing `{scale_name}`"))?;
    let global_scale_entry = ckpt
        .get(&global_scale_name)
        .with_context(|| format!("missing `{global_scale_name}`"))?;

    ensure!(
        weight_entry.dtype == Dtype::U8 && weight_entry.shape == [vocab_size, hidden_size / 2],
        "unexpected weight `{weight_name}`: {:?} {:?}",
        weight_entry.dtype,
        weight_entry.shape
    );
    ensure!(
        (scale_entry.dtype == Dtype::F8_E4M3 || scale_entry.dtype == Dtype::U8)
            && scale_entry.shape == [vocab_size, hidden_size / 16],
        "unexpected scale `{scale_name}`: {:?} {:?}",
        scale_entry.dtype,
        scale_entry.shape
    );
    let global_scale_bytes = ckpt.bytes(global_scale_entry);
    ensure!(
        global_scale_entry.dtype == Dtype::F32 && global_scale_bytes.len() == 4,
        "unexpected `{global_scale_name}`: {:?} ({} bytes)",
        global_scale_entry.dtype,
        global_scale_bytes.len()
    );
    let gs2 = f32::from_le_bytes(global_scale_bytes.try_into().expect("4 bytes"));

    Ok(HostNvfp4Table {
        w_u8: ckpt.bytes(weight_entry).to_vec(),
        sc_u8: ckpt.bytes(scale_entry).to_vec(),
        gs2,
        vocab_size,
        hidden_size,
    })
}

fn load_bf16(
    stream: &Arc<CudaStream>,
    ckpt: &Checkpoint,
    name: &str,
    expected_shape: &[usize],
) -> Result<CudaSlice<u8>> {
    let entry = ckpt
        .get(name)
        .with_context(|| format!("missing tensor `{name}`"))?;
    ensure!(
        entry.dtype == Dtype::BF16,
        "expected BF16 for `{name}`, got {:?}",
        entry.dtype
    );
    ensure!(
        entry.shape == expected_shape,
        "shape mismatch for `{name}`: got {:?}, expected {expected_shape:?}",
        entry.shape
    );
    Ok(stream.clone_htod(ckpt.bytes(entry))?)
}

fn load_nvfp4(
    stream: &Arc<CudaStream>,
    ckpt: &Checkpoint,
    prefix: &str,
    out_dim: usize,
    in_dim: usize,
) -> Result<Nvfp4Linear> {
    let weight_name = format!("{prefix}.weight");
    let scale_name = format!("{prefix}.weight_scale");
    let global_scale_name = format!("{prefix}.weight_scale_2");

    let weight_entry = ckpt
        .get(&weight_name)
        .with_context(|| format!("missing `{weight_name}`"))?;
    let scale_entry = ckpt
        .get(&scale_name)
        .with_context(|| format!("missing `{scale_name}`"))?;
    let global_scale_entry = ckpt
        .get(&global_scale_name)
        .with_context(|| format!("missing `{global_scale_name}`"))?;

    ensure!(
        weight_entry.dtype == Dtype::U8 && weight_entry.shape == [out_dim, in_dim / 2],
        "unexpected weight `{weight_name}`: {:?} {:?}",
        weight_entry.dtype,
        weight_entry.shape
    );
    ensure!(
        (scale_entry.dtype == Dtype::F8_E4M3 || scale_entry.dtype == Dtype::U8)
            && scale_entry.shape == [out_dim, in_dim / 16],
        "unexpected scale `{scale_name}`: {:?} {:?}",
        scale_entry.dtype,
        scale_entry.shape
    );
    let global_scale_bytes = ckpt.bytes(global_scale_entry);
    ensure!(
        global_scale_entry.dtype == Dtype::F32 && global_scale_bytes.len() == 4,
        "unexpected `{global_scale_name}`: {:?} ({} bytes)",
        global_scale_entry.dtype,
        global_scale_bytes.len()
    );
    let gs2 = f32::from_le_bytes(global_scale_bytes.try_into().expect("4 bytes"));

    Ok(Nvfp4Linear {
        w_u8: stream.clone_htod(ckpt.bytes(weight_entry))?,
        sc_u8: stream.clone_htod(ckpt.bytes(scale_entry))?,
        gs2,
        out_dim,
        in_dim,
    })
}

fn load_dflash_linear(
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

#[expect(
    clippy::too_many_arguments,
    reason = "computes exact DFlash-2 candidate selector bilinear scores on host and walks the 15-slot lattice"
)]
fn walk_selector_lattice_host(
    anchor_tok: u32,
    cand_ids: &[u32],
    unary_logits: &[f32],
    h_proj: &[u16],
    pred_cb: &[u16],
    succ_cb: &[u16],
    n_slots: usize,
    top_k: usize,
    rank: usize,
    temperature: f32,
    rng: &mut u64,
) -> (Vec<u32>, Vec<[f32; 16]>) {
    let mut toks = Vec::with_capacity(n_slots);
    let mut qs = Vec::with_capacity(n_slots);
    let greedy = temperature <= 0.0;
    let mut pred_tok = anchor_tok;
    let mut ph = vec![0.0_f32; rank];
    let mut row_scores = [0.0_f32; 16];

    for e in 0..n_slots {
        let pred_row = &pred_cb[pred_tok as usize * rank..(pred_tok as usize + 1) * rank];
        let h_row = &h_proj[e * rank..(e + 1) * rank];
        for d in 0..rank {
            ph[d] = bf16_bits_to_f32(pred_row[d]) * bf16_bits_to_f32(h_row[d]);
        }

        for (c, score_slot) in row_scores[..top_k].iter_mut().enumerate() {
            let succ_tok = cand_ids[e * top_k + c] as usize;
            let succ_row = &succ_cb[succ_tok * rank..(succ_tok + 1) * rank];
            // Match `mg_dflash_selector_score`'s 8-warp (32-lane) FP32 reduction order.
            let mut tot = 0.0_f32;
            let n_warps = rank / 32;
            for w in 0..n_warps {
                let base = w * 32;
                let mut lane_sum = 0.0_f32;
                for l in 0..32 {
                    lane_sum += ph[base + l] * bf16_bits_to_f32(succ_row[base + l]);
                }
                tot += lane_sum;
            }
            for d in (n_warps * 32)..rank {
                tot += ph[d] * bf16_bits_to_f32(succ_row[d]);
            }
            *score_slot = unary_logits[e * top_k + c] + tot;
        }

        let row = &row_scores[..top_k];
        let mut q_row = [0.0_f32; 16];
        let chosen_c = if greedy {
            let mut best_c = 0usize;
            let mut best_s = f32::NEG_INFINITY;
            for (c, &s) in row.iter().enumerate() {
                if s > best_s {
                    best_s = s;
                    best_c = c;
                }
            }
            q_row[best_c] = 1.0;
            best_c
        } else {
            let inv_t = 1.0_f32 / temperature;
            let mut m = f32::NEG_INFINITY;
            for &s in row {
                m = m.max(s * inv_t);
            }
            let mut sum = 0.0_f32;
            for (c, &s) in row.iter().enumerate() {
                let w = (s * inv_t - m).exp();
                q_row[c] = w;
                sum += w;
            }
            let inv_sum = 1.0_f32 / sum.max(1e-30);
            for p in &mut q_row[..top_k] {
                *p *= inv_sum;
            }
            let u = splitmix64_f32(rng);
            let mut cdf = 0.0_f32;
            let mut chosen = top_k - 1;
            for (c, &p) in q_row[..top_k].iter().enumerate() {
                cdf += p;
                if u < cdf {
                    chosen = c;
                    break;
                }
            }
            chosen
        };
        let next_tok = cand_ids[e * top_k + chosen_c];
        toks.push(next_tok);
        qs.push(q_row);
        pred_tok = next_tok;
    }
    (toks, qs)
}

/// Samples a token from host FP32 logits (greedy when `temperature <= 0.0`, otherwise top-k / top-p).
#[must_use]
pub fn sample_logits_host(logits: &[f32], sampling: &SamplingParams, rng: &mut u64) -> u32 {
    if sampling.temperature <= 0.0 {
        return argmax_f32(logits);
    }
    let probs = softmax_with_sampling(logits, sampling);
    let u = splitmix64_f32(rng);
    let mut cdf = 0.0_f32;
    for (i, &p) in probs.iter().enumerate() {
        cdf += p;
        if u < cdf {
            return i as u32;
        }
    }
    (probs.len() - 1) as u32
}

fn argmax_f32(xs: &[f32]) -> u32 {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in xs.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i as u32
}

fn splitmix64_f32(state: &mut u64) -> f32 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    ((z >> 40) as f32) * (1.0 / ((1u32 << 24) as f32))
}

#[expect(
    clippy::too_many_lines,
    reason = "host top-k/top-p/min-p filtered softmax fallback"
)]
fn softmax_with_sampling(logits: &[f32], sampling: &SamplingParams) -> Vec<f32> {
    let inv_t = 1.0_f32 / sampling.temperature.max(1e-6);
    let n = logits.len();
    let mut probs = vec![0.0_f32; n];
    if n == 0 {
        return probs;
    }

    let top_k = if sampling.top_k > 0 && (sampling.top_k as usize) < n {
        sampling.top_k as usize
    } else {
        0
    };
    let use_top_p = sampling.top_p > 0.0 && sampling.top_p < 1.0;
    let use_min_p = sampling.min_p > 0.0 && sampling.min_p < 1.0;

    if top_k > 0 {
        let mut idx: Vec<(u32, f32)> = logits
            .iter()
            .enumerate()
            .map(|(i, &v)| (i as u32, v))
            .collect();
        let kth = top_k - 1;
        idx.select_nth_unstable_by(kth, |a, b| b.1.total_cmp(&a.1));
        let top = &mut idx[..top_k];
        top.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        let max_v = top[0].1 * inv_t;
        let mut weights = Vec::with_capacity(top_k);
        let mut sum = 0.0_f32;
        for &(id, l) in top.iter() {
            let w = (l * inv_t - max_v).exp();
            weights.push((id, w));
            sum += w;
        }
        let inv_sum = 1.0_f32 / sum.max(1e-30);
        let p_max = weights[0].1 * inv_sum;
        let min_p_thresh = if use_min_p {
            p_max * sampling.min_p
        } else {
            0.0
        };
        let mut kept_sum = 0.0_f32;
        let mut cum = 0.0_f32;
        for (rank, &(id, w)) in weights.iter().enumerate() {
            let p = w * inv_sum;
            if rank > 0 && p < min_p_thresh {
                break;
            }
            probs[id as usize] = w;
            kept_sum += w;
            cum += p;
            if use_top_p && cum >= sampling.top_p {
                break;
            }
        }
        let norm = 1.0_f32 / kept_sum.max(1e-30);
        for &(id, _) in &weights {
            let p = &mut probs[id as usize];
            if *p > 0.0 {
                *p *= norm;
            }
        }
        return probs;
    }

    let mut max_v = f32::NEG_INFINITY;
    for &l in logits {
        let v = l * inv_t;
        if v > max_v {
            max_v = v;
        }
    }
    let mut sum = 0.0_f32;
    for (p, &l) in probs.iter_mut().zip(logits) {
        let w = (l * inv_t - max_v).exp();
        *p = w;
        sum += w;
    }
    let inv_sum = 1.0_f32 / sum.max(1e-30);
    for p in &mut probs {
        *p *= inv_sum;
    }
    if use_top_p || use_min_p {
        let mut active: Vec<(u32, f32)> = probs
            .iter()
            .enumerate()
            .filter(|&(_, &p)| p > 1e-9)
            .map(|(i, &p)| (i as u32, p))
            .collect();
        active.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        if !active.is_empty() {
            let min_p_thresh = if use_min_p {
                active[0].1 * sampling.min_p
            } else {
                0.0
            };
            probs.fill(0.0);
            let mut kept_sum = 0.0_f32;
            let mut cum = 0.0_f32;
            for (rank, &(id, p)) in active.iter().enumerate() {
                if rank > 0 && p < min_p_thresh {
                    break;
                }
                probs[id as usize] = p;
                kept_sum += p;
                cum += p;
                if use_top_p && cum >= sampling.top_p {
                    break;
                }
            }
            let norm = 1.0_f32 / kept_sum.max(1e-30);
            for &(id, _) in &active {
                let p = &mut probs[id as usize];
                if *p > 0.0 {
                    *p *= norm;
                }
            }
        }
    }
    probs
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;

    fn cuda_mem_used_bytes() -> Result<(usize, usize)> {
        let mut free = 0usize;
        let mut total = 0usize;
        // SAFETY: valid mutable pointers for CUDA driver memory query.
        unsafe { sys::cuMemGetInfo_v2(&raw mut free, &raw mut total) }
            .result()
            .context("cuMemGetInfo_v2")?;
        Ok((total.saturating_sub(free), total))
    }

    #[test]
    #[ignore = "requires CUDA GPU and SIPHON_MODEL pointing to Muse-Glimmer-1.5-30B-NVFP4"]
    fn cuda_host_embed_bit_exact_vs_gpu_kernel() -> Result<()> {
        let model_dir = PathBuf::from(
            std::env::var("SIPHON_MODEL")
                .context("set SIPHON_MODEL to Muse-Glimmer-1.5-30B-NVFP4 directory")?,
        );
        let cfg = MuseGlimmerConfig::load(&model_dir)?;
        let gpu = Gpu::new(0)?;
        let profile = ModelKernelProfile::MuseGlimmer(MuseGlimmerProfile {
            hidden_size: cfg.hidden_size,
            intermediate_size: cfg.intermediate_size,
            n_layers: cfg.num_hidden_layers,
            rms_norm_eps: cfg.rms_norm_eps,
        });
        let modules = Cubins::for_profile(&profile)?;
        let module = modules.load(gpu.context(), "muse_glimmer", None)?;
        let embed_fn = modules.load_function(gpu.context(), &module, "mg_embed_nvfp4")?;

        let ckpt = Checkpoint::open(&model_dir)?;
        let pfx = cfg.weight_prefix();
        let h = cfg.hidden_size;
        let host_tbl = load_nvfp4_host(&ckpt, &format!("{pfx}embed_tokens"), cfg.vocab_size, h)?;
        let gpu_tbl = load_nvfp4(
            gpu.stream(),
            &ckpt,
            &format!("{pfx}embed_tokens"),
            cfg.vocab_size,
            h,
        )?;

        let test_toks: Vec<u32> = vec![
            0, 1, 42, 1024, 50_000, 100_000, 199_999, 200_000, 200_001, 200_008, 200_092, 201_818,
            201_818, 201_818, 202_047,
        ];
        let n = test_toks.len();
        let stream = gpu.stream();
        let d_toks = stream.clone_htod(&test_toks)?;
        let d_out = stream.alloc_zeros::<u8>(n * h * 2)?;

        for apply_norm in [false, true] {
            let mut host_out = vec![0u8; n * h * 2];
            host_tbl.dequant_rows_to_bf16_bytes(
                &test_toks,
                apply_norm,
                cfg.rms_norm_eps,
                &mut host_out,
            )?;

            let mut a = KernelArgs::default();
            a.arg(d_toks.device_ptr(stream).0)
                .arg(gpu_tbl.w_u8.device_ptr(stream).0)
                .arg(gpu_tbl.sc_u8.device_ptr(stream).0)
                .arg(d_out.device_ptr(stream).0)
                .arg(gpu_tbl.gs2)
                .arg(cfg.rms_norm_eps)
                .arg(h as u32)
                .arg(n as u32)
                .arg(u32::from(apply_norm));
            // SAFETY: matches `mg_embed_nvfp4`.
            unsafe {
                a.launch(stream, &embed_fn, lcfg((n as u32, 1, 1), (256, 1, 1)))?;
            }
            let mut gpu_out = vec![0u8; n * h * 2];
            stream.memcpy_dtoh(&d_out, &mut gpu_out)?;

            let mut mismatches = 0usize;
            let mut max_ulp = 0u32;
            for (hc, gc) in host_out
                .as_chunks::<2>()
                .0
                .iter()
                .zip(gpu_out.as_chunks::<2>().0.iter())
            {
                let hb = u16::from_le_bytes(*hc);
                let gb = u16::from_le_bytes(*gc);
                if hb != gb {
                    mismatches += 1;
                    max_ulp = max_ulp.max(u32::from(hb.abs_diff(gb)));
                }
            }
            eprintln!(
                "[embed-parity] apply_norm={apply_norm}: mismatches={mismatches}/{}, max_bf16_ulp={max_ulp}",
                n * h
            );
            if apply_norm {
                assert!(
                    max_ulp <= 1,
                    "normed embed_tokens differed by >1 BF16 ULP ({max_ulp})"
                );
            } else {
                assert_eq!(mismatches, 0, "raw embed_tokens must be 100% bit-exact");
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA GPU, SIPHON_MODEL, and SIPHON_DFLASH"]
    fn cuda_dflash2_4096_swa_wrap_64_token_greedy_parity() -> Result<()> {
        let model_dir = PathBuf::from(
            std::env::var("SIPHON_MODEL")
                .context("set SIPHON_MODEL to Muse-Glimmer-1.5-30B-NVFP4 directory")?,
        );
        let dflash_dir = PathBuf::from(
            std::env::var("SIPHON_DFLASH")
                .context("set SIPHON_DFLASH to Muse-Glimmer-1.5-30B-NVFP4-assistant directory")?,
        );
        let mut model = MuseGlimmerCudaModel::new(
            &model_dir,
            Some(&dflash_dir),
            MuseGlimmerKvMode::Nvfp4,
            8192,
        )?;

        // Build a deterministic 4096-token prompt (> 2048 so SWA ring wraps!).
        let base_prompt: Vec<u32> = vec![
            200_000, 128_000, 200_006, 9125, 200_007, 1500, 220, 330, 440, 550, 660, 770, 880, 990,
            1100, 1200,
        ];
        let mut prompt_ids = Vec::with_capacity(4096);
        prompt_ids.push(model.config().bos_token_id);
        while prompt_ids.len() < 4096 {
            let idx = prompt_ids.len();
            prompt_ids.push(base_prompt[idx % base_prompt.len()] % 50_000 + 100);
        }

        let greedy = SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
            min_p: 0.0,
            top_k: 0,
            seed: 42,
        };

        // 1. Plain M=1 greedy baseline (64 tokens)
        let mut rng_a = 42u64;
        let first_logits = model.prefill(&prompt_ids)?;
        let mut next = sample_logits_host(&first_logits, &greedy, &mut rng_a);
        let mut plain_toks = Vec::with_capacity(64);
        plain_toks.push(next);
        for _ in 1..64 {
            next = model.step_greedy(next)?;
            plain_toks.push(next);
        }

        // 2. DFlash-2 greedy speculative decode (64 tokens) starting at pos = 4096!
        model.reset();
        let mut rng_b = 42u64;
        let first_logits_s = model.prefill(&prompt_ids)?;
        let mut anchor = sample_logits_host(&first_logits_s, &greedy, &mut rng_b);
        let mut spec_toks = Vec::with_capacity(64);
        spec_toks.push(anchor);
        let mut total_acc = 0usize;
        let mut total_prop = 0usize;
        let mut rounds = 0usize;
        let t_dec = Instant::now();
        while spec_toks.len() < 64 {
            let res = model.step_dflash2(anchor, &greedy, &mut rng_b)?;
            total_acc += res.accepted_drafts;
            total_prop += res.proposed_drafts;
            rounds += 1;
            for &t in &res.emitted {
                if spec_toks.len() < 64 {
                    spec_toks.push(t);
                }
                anchor = t;
            }
        }
        let dec_s = t_dec.elapsed().as_secs_f64();
        let matches = plain_toks
            .iter()
            .zip(&spec_toks)
            .filter(|(a, b)| a == b)
            .count();
        eprintln!(
            "[swa-wrap-4096-parity] matched={matches}/64 | rounds={rounds} | accept={total_acc}/{total_prop} ({:.2} tok/round) | speed={:.1} tok/s",
            63.0 / rounds.max(1) as f64,
            63.0 / dec_s.max(1e-9),
        );
        assert_eq!(
            plain_toks, spec_toks,
            "DFlash-2 diverged from plain M=1 decode after SWA-2048 wrap (matched {matches}/64)"
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA GPU (>= 24 GiB), SIPHON_MODEL, and SIPHON_DFLASH"]
    fn cuda_1m_dflash2_vision_vram_and_4k_peak_proof() -> Result<()> {
        let model_dir = PathBuf::from(
            std::env::var("SIPHON_MODEL")
                .context("set SIPHON_MODEL to Muse-Glimmer-1.5-30B-NVFP4 directory")?,
        );
        let dflash_dir = PathBuf::from(
            std::env::var("SIPHON_DFLASH")
                .context("set SIPHON_DFLASH to Muse-Glimmer-1.5-30B-NVFP4-assistant directory")?,
        );
        let mut model = MuseGlimmerCudaModel::new(
            &model_dir,
            Some(&dflash_dir),
            MuseGlimmerKvMode::Nvfp4,
            1_048_576,
        )?;
        model.attach_vision(&model_dir)?;

        let budget = model.vram_budget();
        let idle_mem = model.gpu.memory()?;
        let (idle_used, total_vram) = cuda_mem_used_bytes()?;
        let gib = 1024.0 * 1024.0 * 1024.0;
        let mib = 1024.0 * 1024.0;
        eprintln!(
            "[vram-1m-proof] IDLE: driver_used={:.3} GiB ({:.1} MiB) / {:.2} GiB | pool_used={:.3} GiB ({:.1} MiB) | actual_alloc={:.3} GiB | idle_bound={:.3} GiB | peak_4k_bound={:.3} GiB",
            idle_used as f64 / gib,
            idle_used as f64 / mib,
            total_vram as f64 / gib,
            idle_mem.pool_used as f64 / gib,
            idle_mem.pool_used as f64 / mib,
            model.actual_allocated_vram_bytes() as f64 / gib,
            budget.idle_vram_bytes() as f64 / gib,
            budget.worst_case_peak_vram_bytes() as f64 / gib,
        );

        // Synthesize a worst-case 4K (128x128 patches = 4096 merged tokens) image and monitor peak VRAM.
        let grid_h = 128usize;
        let grid_w = 128usize;
        let n_patches = grid_h * grid_w;
        let patches = vec![0.25_f32; n_patches * 1176];
        let img = siphon::muse_glimmer_vision::MuseGlimmerPreparedImage {
            grid_h,
            grid_w,
            merged_tokens: 4096,
            patches,
            hash: [7u8; 32],
        };

        // Measure VRAM right after reserving 16,384 patches + encoding 4K image.
        let vis = model.vision.as_mut().expect("vision attached");
        vis.reserve(n_patches)?;
        let (reserved_used, _) = cuda_mem_used_bytes()?;
        let out_emb = vis.encode_image_bf16(&img)?;
        let (post_encode_with_out_used, _) = cuda_mem_used_bytes()?;
        let post_encode_mem = model.gpu.memory()?;
        drop(out_emb);
        model.gpu.trim_mem_pool()?;
        let (after_drop_used, _) = cuda_mem_used_bytes()?;
        let after_drop_mem = model.gpu.memory()?;

        let observed_peak = reserved_used.max(post_encode_with_out_used).max(idle_used);
        eprintln!(
            "[vram-1m-proof] 4K ENCODE: reserved_used={:.3} GiB ({:.1} MiB), post_encode_with_out={:.3} GiB ({:.1} MiB, pool_used={:.1} MiB), after_drop={:.3} GiB ({:.1} MiB, pool_used={:.1} MiB), peak_delta={:.1} MiB",
            reserved_used as f64 / gib,
            reserved_used as f64 / mib,
            post_encode_with_out_used as f64 / gib,
            post_encode_with_out_used as f64 / mib,
            post_encode_mem.pool_used as f64 / mib,
            after_drop_used as f64 / gib,
            after_drop_used as f64 / mib,
            after_drop_mem.pool_used as f64 / mib,
            observed_peak.saturating_sub(idle_used) as f64 / mib,
        );
        assert_eq!(
            after_drop_mem.pool_used, idle_mem.pool_used,
            "VisionScratch + output must return pool_used to exact idle level after drop"
        );
        let max_allowed_bytes: usize = 23_347 * 1024 * 1024; // 22.80 GiB
        assert!(
            observed_peak < max_allowed_bytes,
            "1M + DFlash-2 + 4K vision peak ({:.3} GiB) exceeded 22.8 GiB!",
            observed_peak as f64 / gib,
        );
        Ok(())
    }
}
