//! CUDA operators for Qwen 4 MoE (`src/ops/qwen4/qwen4.cu`).

use std::sync::Arc;

use anyhow::{Context as _, ensure};
use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg as _,
};
use half::bf16;

use crate::{
    DeviceIn, DeviceOut,
    gpu::{Cubins, cubin},
};

const BLOCK_256: u32 = 256;
const BLOCK_128: u32 = 128;

/// Resolved CUDA kernels for Qwen 4 MoE layers.
#[derive(Debug)]
pub struct Qwen4Ops {
    embed_repeat: CudaFunction,
    embed_only: CudaFunction,
    mtp_fuse_add: CudaFunction,
    rms_norm_1p: CudaFunction,
    hc_silu_div: CudaFunction,
    hc_mix: CudaFunction,
    hc_inject: CudaFunction,
    ple_gather_fp8: CudaFunction,
    ple_update_hist: CudaFunction,
    ple_gate: CudaFunction,
    ple_dilated_conv_add: CudaFunction,
    ple_dilated_conv_add_verify: CudaFunction,
    gdn_conv1d_silu: CudaFunction,
    gdn_conv1d_silu_verify: CudaFunction,
    gdn_recurrence: CudaFunction,
    gdn_recurrence_verify: CudaFunction,
    rms_norm_gated: CudaFunction,
    qsa_prep_kv: CudaFunction,
    qsa_indexer_prep_q: CudaFunction,
    qsa_indexer_update_k: CudaFunction,
    qsa_indexer_update_k_verify: CudaFunction,
    qsa_indexer_select: CudaFunction,
    qsa_attention: CudaFunction,
    moe_router: CudaFunction,
    swiglu: CudaFunction,
    experts_gate_up_decode: CudaFunction,
    experts_down_combine_decode: CudaFunction,
    experts_gate_up_rows: CudaFunction,
    experts_down_combine_rows: CudaFunction,
    mtp_experts_gate_up_fp8: CudaFunction,
    mtp_experts_down_combine_fp8: CudaFunction,
    argmax_bf16: CudaFunction,
    argmax_bf16_rows: CudaFunction,
    add_i32: CudaFunction,
    quantize_fp8_rows: CudaFunction,
    gemv_fp8: CudaFunction,
    gemv_fp8_rows: CudaFunction,
    tiny_gemv_bf16_rows: CudaFunction,
}

impl Qwen4Ops {
    /// Loads the Qwen 4 kernel module into `ctx`.
    ///
    /// # Errors
    ///
    /// Returns an error if the embedded cubin or any kernel symbol fails to load.
    pub fn load(ctx: &Arc<CudaContext>) -> anyhow::Result<Self> {
        Self::load_with(ctx, &Cubins::default())
    }

    pub(crate) fn load_with(ctx: &Arc<CudaContext>, cubins: &Cubins<'_>) -> anyhow::Result<Self> {
        let module = cubins.load(ctx, "qwen4", cubin!("qwen4"))?;
        let get = |name: &str| {
            module
                .load_function(name)
                .with_context(|| format!("loading qwen4 kernel {name}"))
        };
        Ok(Self {
            embed_repeat: get("qwen4_embed_repeat")?,
            embed_only: get("qwen4_embed_only")?,
            mtp_fuse_add: get("qwen4_mtp_fuse_add")?,
            rms_norm_1p: get("qwen4_rms_norm_1p")?,
            hc_silu_div: get("qwen4_hc_silu_div")?,
            hc_mix: get("qwen4_hc_mix")?,
            hc_inject: get("qwen4_hc_inject")?,
            ple_gather_fp8: get("qwen4_ple_gather_fp8")?,
            ple_update_hist: get("qwen4_ple_update_hist")?,
            ple_gate: get("qwen4_ple_gate")?,
            ple_dilated_conv_add: get("qwen4_ple_dilated_conv_add")?,
            ple_dilated_conv_add_verify: get("qwen4_ple_dilated_conv_add_verify")?,
            gdn_conv1d_silu: get("qwen4_gdn_conv1d_silu")?,
            gdn_conv1d_silu_verify: get("qwen4_gdn_conv1d_silu_verify")?,
            gdn_recurrence: get("qwen4_gdn_recurrence")?,
            gdn_recurrence_verify: get("qwen4_gdn_recurrence_verify")?,
            rms_norm_gated: get("qwen4_rms_norm_gated")?,
            qsa_prep_kv: get("qwen4_qsa_prep_kv")?,
            qsa_indexer_prep_q: get("qwen4_qsa_indexer_prep_q")?,
            qsa_indexer_update_k: get("qwen4_qsa_indexer_update_k")?,
            qsa_indexer_update_k_verify: get("qwen4_qsa_indexer_update_k_verify")?,
            qsa_indexer_select: get("qwen4_qsa_indexer_select")?,
            qsa_attention: get("qwen4_qsa_attention")?,
            moe_router: get("qwen4_moe_router")?,
            swiglu: get("qwen4_swiglu")?,
            experts_gate_up_decode: get("qwen4_experts_gate_up_nvfp4_decode")?,
            experts_down_combine_decode: get("qwen4_experts_down_combine_nvfp4_decode")?,
            experts_gate_up_rows: get("qwen4_experts_gate_up_nvfp4_rows")?,
            experts_down_combine_rows: get("qwen4_experts_down_combine_nvfp4_rows")?,
            mtp_experts_gate_up_fp8: get("qwen4_mtp_experts_gate_up_fp8")?,
            mtp_experts_down_combine_fp8: get("qwen4_mtp_experts_down_combine_fp8")?,
            argmax_bf16: get("qwen4_argmax_bf16")?,
            argmax_bf16_rows: get("qwen4_argmax_bf16_rows")?,
            add_i32: get("qwen4_add_i32")?,
            quantize_fp8_rows: get("qwen4_quantize_fp8_rows")?,
            gemv_fp8: get("qwen4_gemv_fp8")?,
            gemv_fp8_rows: get("qwen4_gemv_fp8_rows")?,
            tiny_gemv_bf16_rows: get("qwen4_tiny_gemv_bf16_rows")?,
        })
    }

    /// Gathers token embeddings from `embed` and repeats across `hc_count` streams.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn embed_repeat(
        &self,
        stream: &Arc<CudaStream>,
        embed: &impl DeviceIn<bf16>,
        token_ids: &impl DeviceIn<u32>,
        out: &mut impl DeviceOut<bf16>,
        rows: usize,
        hidden: usize,
        hc_count: usize,
    ) -> anyhow::Result<()> {
        let embed = embed.view();
        let token_ids = token_ids.view();
        let mut out = out.view_mut();
        let hc_hidden = hc_count * hidden;
        ensure!(out.len() >= rows * hc_hidden);
        let cfg = LaunchConfig {
            grid_dim: (
                u32::try_from(rows)?,
                u32::try_from(hc_hidden.div_ceil(BLOCK_256 as usize))?,
                1,
            ),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        let rows_i = i32::try_from(rows)?;
        let hidden_i = i32::try_from(hidden)?;
        let hc_i = i32::try_from(hc_count)?;
        // SAFETY: shapes validated above and buffers belong to `stream`'s context.
        unsafe {
            stream
                .launch_builder(&self.embed_repeat)
                .arg(&embed)
                .arg(&token_ids)
                .arg(&mut out)
                .arg(&rows_i)
                .arg(&hidden_i)
                .arg(&hc_i)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// Gemma-style 1-centered grouped RMSNorm: `(x / rms) * (1 + w)`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn rms_norm_1p(
        &self,
        stream: &Arc<CudaStream>,
        x: &impl DeviceIn<bf16>,
        w: &impl DeviceIn<bf16>,
        out: &mut impl DeviceOut<bf16>,
        total_groups: usize,
        group_size: usize,
        eps: f32,
    ) -> anyhow::Result<()> {
        let x = x.view();
        let w = w.view();
        let mut out = out.view_mut();
        let total = total_groups * group_size;
        ensure!(x.len() >= total && out.len() >= total);
        ensure!(w.len() >= group_size && w.len().is_multiple_of(group_size));
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(total_groups)?, 1, 1),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        let groups_i = i32::try_from(total_groups)?;
        let width_i = i32::try_from(group_size)?;
        let weight_len_i = i32::try_from(w.len())?;
        // SAFETY: buffer bounds verified above.
        unsafe {
            stream
                .launch_builder(&self.rms_norm_1p)
                .arg(&x)
                .arg(&w)
                .arg(&mut out)
                .arg(&groups_i)
                .arg(&width_i)
                .arg(&weight_len_i)
                .arg(&eps)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// In-place `down = silu(down / hc_count)` and optional `inj_w = 2 * sigmoid(inj / hc_count)`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn hc_silu_div(
        &self,
        stream: &Arc<CudaStream>,
        down: &mut impl DeviceOut<bf16>,
        inj_logits: Option<&CudaSlice<bf16>>,
        inj_w: Option<&mut CudaSlice<f32>>,
        rows: usize,
        hc_lowrank: usize,
        hc_count: usize,
    ) -> anyhow::Result<()> {
        let mut down = down.view_mut();
        let total_down = rows * hc_lowrank;
        ensure!(down.len() >= total_down);
        let cfg = LaunchConfig {
            grid_dim: (
                u32::try_from(total_down.div_ceil(BLOCK_256 as usize))?,
                1,
                1,
            ),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        let rows_i = i32::try_from(rows)?;
        let lr_i = i32::try_from(hc_lowrank)?;
        let hc_i = i32::try_from(hc_count)?;
        let null_ptr: u64 = 0;
        // SAFETY: non-null pointers come from live `CudaSlice` views; null pointers are guarded in CUDA.
        unsafe {
            let mut b = stream.launch_builder(&self.hc_silu_div);
            b.arg(&mut down);
            match (inj_logits, inj_w) {
                (Some(il), Some(iw)) => {
                    b.arg(il).arg(iw);
                }
                _ => {
                    b.arg(&null_ptr).arg(&null_ptr);
                }
            }
            b.arg(&rows_i).arg(&lr_i).arg(&hc_i).launch(cfg)?;
        }
        Ok(())
    }

    /// Fuses `sigmoid(up)` and averages across `hc_count` streams.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn hc_mix(
        &self,
        stream: &Arc<CudaStream>,
        up_logits: &impl DeviceIn<bf16>,
        hyper_normed: &impl DeviceIn<bf16>,
        mixed: &mut impl DeviceOut<bf16>,
        rows: usize,
        hidden: usize,
        hc_count: usize,
    ) -> anyhow::Result<()> {
        let up_logits = up_logits.view();
        let hyper_normed = hyper_normed.view();
        let mut mixed = mixed.view_mut();
        let cfg = LaunchConfig {
            grid_dim: (
                u32::try_from(rows)?,
                u32::try_from(hidden.div_ceil(BLOCK_256 as usize))?,
                1,
            ),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        let rows_i = i32::try_from(rows)?;
        let hidden_i = i32::try_from(hidden)?;
        let hc_i = i32::try_from(hc_count)?;
        // SAFETY: buffer shapes checked by caller.
        unsafe {
            stream
                .launch_builder(&self.hc_mix)
                .arg(&up_logits)
                .arg(&hyper_normed)
                .arg(&mut mixed)
                .arg(&rows_i)
                .arg(&hidden_i)
                .arg(&hc_i)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// In-place broadcast injection: `hyper[r, s, d] += block_out[r, d] * inj_w[r, s]`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn hc_inject(
        &self,
        stream: &Arc<CudaStream>,
        hyper: &mut impl DeviceOut<bf16>,
        block_out: &impl DeviceIn<bf16>,
        inj_w: &impl DeviceIn<f32>,
        rows: usize,
        hidden: usize,
        hc_count: usize,
    ) -> anyhow::Result<()> {
        let mut hyper = hyper.view_mut();
        let block_out = block_out.view();
        let inj_w = inj_w.view();
        let hc_hidden = hc_count * hidden;
        let cfg = LaunchConfig {
            grid_dim: (
                u32::try_from(rows)?,
                u32::try_from(hc_hidden.div_ceil(BLOCK_256 as usize))?,
                1,
            ),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        let rows_i = i32::try_from(rows)?;
        let hidden_i = i32::try_from(hidden)?;
        let hc_i = i32::try_from(hc_count)?;
        // SAFETY: buffer shapes validated by model allocation.
        unsafe {
            stream
                .launch_builder(&self.hc_inject)
                .arg(&mut hyper)
                .arg(&block_out)
                .arg(&inj_w)
                .arg(&rows_i)
                .arg(&hidden_i)
                .arg(&hc_i)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// Gathers hashed n-gram embeddings from host-mapped FP8 table and updates 2-token history.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn ple_gather_fp8(
        &self,
        stream: &Arc<CudaStream>,
        ple_table: &impl DeviceIn<u8>,
        ple_weight_scale: f32,
        token_ids: &impl DeviceIn<u32>,
        token_hist: &mut CudaSlice<i64>,
        multipliers: &CudaSlice<i64>,
        head_vocab_sizes: &CudaSlice<i64>,
        head_offsets: &CudaSlice<i64>,
        out: &mut impl DeviceOut<bf16>,
        rows: usize,
        heads_per_ngram: usize,
        ple_head_dim: usize,
        eos_id: i64,
    ) -> anyhow::Result<()> {
        let ple_table = ple_table.view();
        let token_ids = token_ids.view();
        let mut out = out.view_mut();
        let ngram_heads = 2 * heads_per_ngram;
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(rows)?, u32::try_from(ngram_heads)?, 1),
            block_dim: (u32::try_from(ple_head_dim)?, 1, 1),
            shared_mem_bytes: 0,
        };
        let rows_i = i32::try_from(rows)?;
        let hpn_i = i32::try_from(heads_per_ngram)?;
        let phd_i = i32::try_from(ple_head_dim)?;
        // SAFETY: UVA host-mapped table and device buffers are valid for `stream`.
        unsafe {
            stream
                .launch_builder(&self.ple_gather_fp8)
                .arg(&ple_table)
                .arg(&ple_weight_scale)
                .arg(&token_ids)
                .arg(&*token_hist)
                .arg(multipliers)
                .arg(head_vocab_sizes)
                .arg(head_offsets)
                .arg(&mut out)
                .arg(&rows_i)
                .arg(&hpn_i)
                .arg(&phd_i)
                .arg(&eos_id)
                .launch(cfg)?;
            stream
                .launch_builder(&self.ple_update_hist)
                .arg(&token_ids)
                .arg(token_hist)
                .arg(&rows_i)
                .launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (1, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// PLE dot-product sqrt-signed gating across all `hc_count` streams.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn ple_gate(
        &self,
        stream: &Arc<CudaStream>,
        key_normed: &impl DeviceIn<bf16>,
        query_normed: &impl DeviceIn<bf16>,
        value: &impl DeviceIn<bf16>,
        gated_value: &mut impl DeviceOut<bf16>,
        rows: usize,
        hidden: usize,
        hc_count: usize,
    ) -> anyhow::Result<()> {
        let key_normed = key_normed.view();
        let query_normed = query_normed.view();
        let value = value.view();
        let mut gated_value = gated_value.view_mut();
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(rows * hc_count)?, 1, 1),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        let rows_i = i32::try_from(rows)?;
        let hidden_i = i32::try_from(hidden)?;
        let hc_i = i32::try_from(hc_count)?;
        // SAFETY: buffer shapes validated by model allocation.
        unsafe {
            stream
                .launch_builder(&self.ple_gate)
                .arg(&key_normed)
                .arg(&query_normed)
                .arg(&value)
                .arg(&mut gated_value)
                .arg(&rows_i)
                .arg(&hidden_i)
                .arg(&hc_i)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// PLE dilated causal depthwise conv1d (`k=4, d=3`) + SiLU + residual add into `hidden_states`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn ple_dilated_conv_add(
        &self,
        stream: &Arc<CudaStream>,
        hidden_states: &mut impl DeviceOut<bf16>,
        gated_value: &impl DeviceIn<bf16>,
        x_normed: &impl DeviceIn<bf16>,
        weight: &CudaSlice<bf16>,
        conv_state: &mut CudaSlice<bf16>,
        rows: usize,
        channels: usize,
    ) -> anyhow::Result<()> {
        let mut hidden_states = hidden_states.view_mut();
        let gated_value = gated_value.view();
        let x_normed = x_normed.view();
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(channels.div_ceil(BLOCK_256 as usize))?, 1, 1),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        let rows_i = i32::try_from(rows)?;
        let ch_i = i32::try_from(channels)?;
        // SAFETY: buffer shapes validated by model allocation.
        unsafe {
            stream
                .launch_builder(&self.ple_dilated_conv_add)
                .arg(&mut hidden_states)
                .arg(&gated_value)
                .arg(&x_normed)
                .arg(weight)
                .arg(conv_state)
                .arg(&rows_i)
                .arg(&ch_i)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// Gated DeltaNet causal depthwise conv1d (`k=4`) + SiLU, updating `conv_state`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn gdn_conv1d_silu(
        &self,
        stream: &Arc<CudaStream>,
        x: &impl DeviceIn<bf16>,
        weight: &CudaSlice<bf16>,
        conv_state: &mut CudaSlice<bf16>,
        out: &mut impl DeviceOut<bf16>,
        rows: usize,
        channels: usize,
    ) -> anyhow::Result<()> {
        let x = x.view();
        let mut out = out.view_mut();
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(channels.div_ceil(BLOCK_256 as usize))?, 1, 1),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        let rows_i = i32::try_from(rows)?;
        let ch_i = i32::try_from(channels)?;
        // SAFETY: buffer shapes validated by model allocation.
        unsafe {
            stream
                .launch_builder(&self.gdn_conv1d_silu)
                .arg(&x)
                .arg(weight)
                .arg(conv_state)
                .arg(&mut out)
                .arg(&rows_i)
                .arg(&ch_i)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// Exact register-resident F32 gated delta rule recurrence for decode or prefill.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn gdn_recurrence(
        &self,
        stream: &Arc<CudaStream>,
        conv_qkv: &impl DeviceIn<bf16>,
        b_in: &impl DeviceIn<bf16>,
        a_in: &impl DeviceIn<bf16>,
        a_log: &CudaSlice<f32>,
        dt_bias: &CudaSlice<f32>,
        state: &mut CudaSlice<f32>,
        core_out: &mut impl DeviceOut<bf16>,
        rows: usize,
        key_heads: usize,
        value_heads: usize,
    ) -> anyhow::Result<()> {
        let conv_qkv = conv_qkv.view();
        let b_in = b_in.view();
        let a_in = a_in.view();
        let mut core_out = core_out.view_mut();
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(value_heads * 4)?, 1, 1),
            block_dim: (BLOCK_128, 1, 1),
            shared_mem_bytes: 0,
        };
        let rows_i = i32::try_from(rows)?;
        let key_heads_i = i32::try_from(key_heads)?;
        let value_heads_i = i32::try_from(value_heads)?;
        // SAFETY: state is `[value_heads, 128, 128]` F32 and outputs are sized for `rows`.
        unsafe {
            stream
                .launch_builder(&self.gdn_recurrence)
                .arg(&conv_qkv)
                .arg(&b_in)
                .arg(&a_in)
                .arg(a_log)
                .arg(dt_bias)
                .arg(state)
                .arg(&mut core_out)
                .arg(&rows_i)
                .arg(&key_heads_i)
                .arg(&value_heads_i)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// Gated RMSNorm (`norm(x) * weight * act(gate)`) for Gated DeltaNet output.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn rms_norm_gated(
        &self,
        stream: &Arc<CudaStream>,
        x: &impl DeviceIn<bf16>,
        gate: &impl DeviceIn<bf16>,
        weight: &CudaSlice<bf16>,
        out: &mut impl DeviceOut<bf16>,
        total_heads: usize,
        eps: f32,
        use_sigmoid: bool,
    ) -> anyhow::Result<()> {
        let x = x.view();
        let gate = gate.view();
        let mut out = out.view_mut();
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(total_heads)?, 1, 1),
            block_dim: (BLOCK_128, 1, 1),
            shared_mem_bytes: 0,
        };
        let th_i = i32::try_from(total_heads)?;
        let sig_i = i32::from(use_sigmoid);
        // SAFETY: buffer shapes validated by model allocation.
        unsafe {
            stream
                .launch_builder(&self.rms_norm_gated)
                .arg(&x)
                .arg(&gate)
                .arg(weight)
                .arg(&mut out)
                .arg(&th_i)
                .arg(&eps)
                .arg(&sig_i)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// Splits Q/gate, applies QK norm + partial RoPE, and stores K & V into KV cache.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn qsa_prep_kv(
        &self,
        stream: &Arc<CudaStream>,
        q_proj_out: &impl DeviceIn<bf16>,
        k_proj_out: &impl DeviceIn<bf16>,
        v_proj_out: &impl DeviceIn<bf16>,
        q_norm_w: &CudaSlice<bf16>,
        k_norm_w: &CudaSlice<bf16>,
        q_out: &mut impl DeviceOut<bf16>,
        gate_out: &mut impl DeviceOut<bf16>,
        k_cache: &mut CudaSlice<bf16>,
        v_cache: &mut CudaSlice<bf16>,
        start_pos_ptr: &CudaSlice<i32>,
        rows: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        eps: f32,
        rope_theta: f32,
    ) -> anyhow::Result<()> {
        let q_proj_out = q_proj_out.view();
        let k_proj_out = k_proj_out.view();
        let v_proj_out = v_proj_out.view();
        let mut q_out = q_out.view_mut();
        let mut gate_out = gate_out.view_mut();
        let cfg = LaunchConfig {
            grid_dim: (
                u32::try_from(rows)?,
                u32::try_from(num_q_heads + num_kv_heads)?,
                1,
            ),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        let rows_i = i32::try_from(rows)?;
        let nq_i = i32::try_from(num_q_heads)?;
        let nkv_i = i32::try_from(num_kv_heads)?;
        // SAFETY: KV caches are sized for capacity >= pos + rows.
        unsafe {
            stream
                .launch_builder(&self.qsa_prep_kv)
                .arg(&q_proj_out)
                .arg(&k_proj_out)
                .arg(&v_proj_out)
                .arg(q_norm_w)
                .arg(k_norm_w)
                .arg(&mut q_out)
                .arg(&mut gate_out)
                .arg(k_cache)
                .arg(v_cache)
                .arg(start_pos_ptr)
                .arg(&rows_i)
                .arg(&nq_i)
                .arg(&nkv_i)
                .arg(&eps)
                .arg(&rope_theta)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// Updates QSA indexer compressed keys and prepares indexer queries; runs top-k selection
    /// when `run_select` is true.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn qsa_indexer(
        &self,
        stream: &Arc<CudaStream>,
        idx_qk: &impl DeviceIn<bf16>,
        q_ln_w: &CudaSlice<bf16>,
        k_ln_w: &CudaSlice<bf16>,
        q_idx_out: &mut CudaSlice<bf16>,
        idx_tail: &mut CudaSlice<bf16>,
        k_comp_cache: &mut CudaSlice<bf16>,
        selected_groups: &mut CudaSlice<i32>,
        score_scratch: &mut CudaSlice<f32>,
        start_pos_ptr: &CudaSlice<i32>,
        rows: usize,
        group_budget: usize,
        max_groups: usize,
        eps: f32,
        rope_theta: f32,
        run_select: bool,
    ) -> anyhow::Result<()> {
        let idx_qk = idx_qk.view();
        let rows_i = i32::try_from(rows)?;
        let gb_i = i32::try_from(group_budget)?;
        let mg_i = i32::try_from(max_groups)?;
        // SAFETY: buffers sized for `rows` and `max_groups`.
        unsafe {
            stream
                .launch_builder(&self.qsa_indexer_prep_q)
                .arg(&idx_qk)
                .arg(q_ln_w)
                .arg(&mut *q_idx_out)
                .arg(start_pos_ptr)
                .arg(&rows_i)
                .arg(&eps)
                .arg(&rope_theta)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(rows * 4)?, 1, 1),
                    block_dim: (BLOCK_128, 1, 1),
                    shared_mem_bytes: 0,
                })?;
            stream
                .launch_builder(&self.qsa_indexer_update_k)
                .arg(&idx_qk)
                .arg(k_ln_w)
                .arg(idx_tail)
                .arg(&mut *k_comp_cache)
                .arg(start_pos_ptr)
                .arg(&rows_i)
                .arg(&eps)
                .arg(&rope_theta)
                .launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (BLOCK_128, 1, 1),
                    shared_mem_bytes: 0,
                })?;
            if run_select {
                stream
                    .launch_builder(&self.qsa_indexer_select)
                    .arg(&*q_idx_out)
                    .arg(&*k_comp_cache)
                    .arg(selected_groups)
                    .arg(score_scratch)
                    .arg(start_pos_ptr)
                    .arg(&rows_i)
                    .arg(&gb_i)
                    .arg(&mg_i)
                    .launch(LaunchConfig {
                        grid_dim: (u32::try_from(rows)?, 1, 1),
                        block_dim: (BLOCK_256, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
        }
        Ok(())
    }

    /// QSA causal GQA + fused `* sigmoid(gate)`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn qsa_attention(
        &self,
        stream: &Arc<CudaStream>,
        q: &impl DeviceIn<bf16>,
        gate: &impl DeviceIn<bf16>,
        k_cache: &CudaSlice<bf16>,
        v_cache: &CudaSlice<bf16>,
        selected_groups: &CudaSlice<i32>,
        attn_out: &mut impl DeviceOut<bf16>,
        start_pos_ptr: &CudaSlice<i32>,
        rows: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        group_budget: usize,
    ) -> anyhow::Result<()> {
        let q = q.view();
        let gate = gate.view();
        let mut attn_out = attn_out.view_mut();
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(rows)?, u32::try_from(num_q_heads)?, 1),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        let rows_i = i32::try_from(rows)?;
        let nq_i = i32::try_from(num_q_heads)?;
        let nkv_i = i32::try_from(num_kv_heads)?;
        let gb_i = i32::try_from(group_budget)?;
        // SAFETY: KV cache capacity >= pos + rows.
        unsafe {
            stream
                .launch_builder(&self.qsa_attention)
                .arg(&q)
                .arg(&gate)
                .arg(k_cache)
                .arg(v_cache)
                .arg(selected_groups)
                .arg(&mut attn_out)
                .arg(start_pos_ptr)
                .arg(&rows_i)
                .arg(&nq_i)
                .arg(&nkv_i)
                .arg(&gb_i)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// Softmax top-k MoE router.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn moe_router(
        &self,
        stream: &Arc<CudaStream>,
        logits: &impl DeviceIn<bf16>,
        topk_ids: &mut CudaSlice<i32>,
        topk_weights: &mut CudaSlice<f32>,
        rows: usize,
        num_experts: usize,
        top_k: usize,
        norm_topk: bool,
    ) -> anyhow::Result<()> {
        let logits = logits.view();
        ensure!(num_experts <= 256);
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(rows)?, 1, 1),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        let rows_i = i32::try_from(rows)?;
        let ne_i = i32::try_from(num_experts)?;
        let tk_i = i32::try_from(top_k)?;
        let norm_i = i32::from(norm_topk);
        // SAFETY: output buffers sized for `rows * top_k`.
        unsafe {
            stream
                .launch_builder(&self.moe_router)
                .arg(&logits)
                .arg(topk_ids)
                .arg(topk_weights)
                .arg(&rows_i)
                .arg(&ne_i)
                .arg(&tk_i)
                .arg(&norm_i)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// Elementwise SwiGLU: `silu(gate) * up`.
    pub fn swiglu(
        &self,
        stream: &Arc<CudaStream>,
        gate: &impl DeviceIn<bf16>,
        up: &impl DeviceIn<bf16>,
        out: &mut impl DeviceOut<bf16>,
        total: usize,
    ) -> anyhow::Result<()> {
        let gate = gate.view();
        let up = up.view();
        let mut out = out.view_mut();
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(total.div_ceil(BLOCK_256 as usize))?, 1, 1),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        let total_i = i32::try_from(total)?;
        // SAFETY: buffers sized for `total`.
        unsafe {
            stream
                .launch_builder(&self.swiglu)
                .arg(&gate)
                .arg(&up)
                .arg(&mut out)
                .arg(&total_i)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// ModelOpt NVFP4 routed expert MLP + fused `+ sigmoid(shared_gate) * shared_out`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the two expert MLP CUDA kernels"
    )]
    pub fn experts_nvfp4(
        &self,
        stream: &Arc<CudaStream>,
        x: &impl DeviceIn<bf16>,
        topk_ids: &CudaSlice<i32>,
        topk_weights: &CudaSlice<f32>,
        gate_w: &CudaSlice<u8>,
        gate_s: &CudaSlice<u8>,
        gate_s2: &CudaSlice<f32>,
        up_w: &CudaSlice<u8>,
        up_s: &CudaSlice<u8>,
        up_s2: &CudaSlice<f32>,
        down_w: &CudaSlice<u8>,
        down_s: &CudaSlice<u8>,
        down_s2: &CudaSlice<f32>,
        mid: &mut CudaSlice<bf16>,
        shared_out: &impl DeviceIn<bf16>,
        shared_gate: &impl DeviceIn<bf16>,
        out: &mut impl DeviceOut<bf16>,
        rows: usize,
        top_k: usize,
        inter: usize,
        hidden: usize,
    ) -> anyhow::Result<()> {
        let x = x.view();
        let shared_out = shared_out.view();
        let shared_gate = shared_gate.view();
        let mut out = out.view_mut();
        let rows_i = i32::try_from(rows)?;
        let tk_i = i32::try_from(top_k)?;
        let inter_i = i32::try_from(inter)?;
        let hidden_i = i32::try_from(hidden)?;

        if rows == 1 {
            // SAFETY: decode-specialized launch with verified dimensions.
            unsafe {
                stream
                    .launch_builder(&self.experts_gate_up_decode)
                    .arg(&x)
                    .arg(topk_ids)
                    .arg(gate_w)
                    .arg(gate_s)
                    .arg(gate_s2)
                    .arg(up_w)
                    .arg(up_s)
                    .arg(up_s2)
                    .arg(&mut *mid)
                    .arg(&inter_i)
                    .arg(&hidden_i)
                    .launch(LaunchConfig {
                        grid_dim: (u32::try_from(top_k)?, u32::try_from(inter.div_ceil(4))?, 1),
                        block_dim: (BLOCK_128, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
                stream
                    .launch_builder(&self.experts_down_combine_decode)
                    .arg(&*mid)
                    .arg(topk_ids)
                    .arg(topk_weights)
                    .arg(down_w)
                    .arg(down_s)
                    .arg(down_s2)
                    .arg(&shared_out)
                    .arg(&shared_gate)
                    .arg(&mut out)
                    .arg(&tk_i)
                    .arg(&inter_i)
                    .arg(&hidden_i)
                    .launch(LaunchConfig {
                        grid_dim: (u32::try_from(hidden.div_ceil(4))?, 1, 1),
                        block_dim: (BLOCK_128, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
        } else {
            // SAFETY: multi-row launch with verified dimensions.
            unsafe {
                stream
                    .launch_builder(&self.experts_gate_up_rows)
                    .arg(&x)
                    .arg(topk_ids)
                    .arg(gate_w)
                    .arg(gate_s)
                    .arg(gate_s2)
                    .arg(up_w)
                    .arg(up_s)
                    .arg(up_s2)
                    .arg(&mut *mid)
                    .arg(&rows_i)
                    .arg(&tk_i)
                    .arg(&inter_i)
                    .arg(&hidden_i)
                    .launch(LaunchConfig {
                        grid_dim: (
                            u32::try_from(rows * top_k)?,
                            u32::try_from(inter.div_ceil(4))?,
                            1,
                        ),
                        block_dim: (BLOCK_128, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
                stream
                    .launch_builder(&self.experts_down_combine_rows)
                    .arg(&*mid)
                    .arg(topk_ids)
                    .arg(topk_weights)
                    .arg(down_w)
                    .arg(down_s)
                    .arg(down_s2)
                    .arg(&shared_out)
                    .arg(&shared_gate)
                    .arg(&mut out)
                    .arg(&rows_i)
                    .arg(&tk_i)
                    .arg(&inter_i)
                    .arg(&hidden_i)
                    .launch(LaunchConfig {
                        grid_dim: (u32::try_from(rows)?, u32::try_from(hidden.div_ceil(4))?, 1),
                        block_dim: (BLOCK_128, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
        }
        Ok(())
    }

    /// Greedy argmax over `[vocab]` BF16 logits into `out_id[0]`.
    pub fn argmax_bf16(
        &self,
        stream: &Arc<CudaStream>,
        logits: &impl DeviceIn<bf16>,
        out_id: &mut CudaSlice<u32>,
        vocab: usize,
    ) -> anyhow::Result<()> {
        let logits = logits.view();
        let vocab_i = i32::try_from(vocab)?;
        // SAFETY: `logits` has `vocab` elements and `out_id` has >= 1 element.
        unsafe {
            stream
                .launch_builder(&self.argmax_bf16)
                .arg(&logits)
                .arg(out_id)
                .arg(&vocab_i)
                .launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (1024, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Adds `delta` to a single device `i32` counter.
    pub fn add_i32(
        &self,
        stream: &Arc<CudaStream>,
        ptr: &mut CudaSlice<i32>,
        delta: i32,
    ) -> anyhow::Result<()> {
        // SAFETY: `ptr` has >= 1 element.
        unsafe {
            stream
                .launch_builder(&self.add_i32)
                .arg(ptr)
                .arg(&delta)
                .launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (1, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Quantizes a BF16 `[rows, k]` matrix into per-row E4M3 FP8 (`q`) + F32 scales (`scale`).
    pub fn quantize_fp8_rows(
        &self,
        stream: &Arc<CudaStream>,
        src: &impl DeviceIn<bf16>,
        dst_q: &mut CudaSlice<u8>,
        dst_scale: &mut CudaSlice<f32>,
        rows: usize,
        k: usize,
    ) -> anyhow::Result<()> {
        let src = src.view();
        ensure!(
            k > 0 && k.is_multiple_of(16),
            "FP8 GEMV requires k % 16 == 0, got {k}"
        );
        ensure!(src.len() == rows * k && dst_q.len() == rows * k && dst_scale.len() == rows);
        let rows_i = i32::try_from(rows)?;
        let k_i = i32::try_from(k)?;
        // SAFETY: dimensions validated above.
        unsafe {
            stream
                .launch_builder(&self.quantize_fp8_rows)
                .arg(&src)
                .arg(dst_q)
                .arg(dst_scale)
                .arg(&rows_i)
                .arg(&k_i)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(rows)?, 1, 1),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Decode (B=1) FP8-E4M3 GEMV: `out[n] = bf16(scale[n] * dot(w[n, :], x[:]))`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn gemv_fp8(
        &self,
        stream: &Arc<CudaStream>,
        w: &CudaSlice<u8>,
        scale: &CudaSlice<f32>,
        x: &impl DeviceIn<bf16>,
        out: &mut impl DeviceOut<bf16>,
        n: usize,
        k: usize,
    ) -> anyhow::Result<()> {
        let x = x.view();
        let mut out = out.view_mut();
        ensure!(k > 0 && k.is_multiple_of(16) && k <= 8192);
        ensure!(w.len() == n * k && scale.len() == n && x.len() == k && out.len() == n);
        let n_i = i32::try_from(n)?;
        let k_i = i32::try_from(k)?;
        let smem = u32::try_from(k * 2)?;
        let (rows_per_warp, block_dim, rows_per_block) = if n >= 4096 {
            (4i32, BLOCK_128, 16usize)
        } else if n <= 1024 {
            (1i32, 32u32, 1usize)
        } else {
            (1i32, BLOCK_128, 4usize)
        };
        // SAFETY: shapes and dynamic SMEM bounds validated above.
        unsafe {
            stream
                .launch_builder(&self.gemv_fp8)
                .arg(w)
                .arg(scale)
                .arg(&x)
                .arg(&mut out)
                .arg(&n_i)
                .arg(&k_i)
                .arg(&rows_per_warp)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(n.div_ceil(rows_per_block))?, 1, 1),
                    block_dim: (block_dim, 1, 1),
                    shared_mem_bytes: smem,
                })?;
        }
        Ok(())
    }

    /// Small-batch (`rows` in `2..=8`) FP8-E4M3 GEMV: `out[r, n] = bf16(scale[n] * dot(w[n, :], x[r, :]))`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn gemv_fp8_rows(
        &self,
        stream: &Arc<CudaStream>,
        w: &CudaSlice<u8>,
        scale: &CudaSlice<f32>,
        x: &impl DeviceIn<bf16>,
        out: &mut impl DeviceOut<bf16>,
        rows: usize,
        n: usize,
        k: usize,
    ) -> anyhow::Result<()> {
        let x = x.view();
        let mut out = out.view_mut();
        ensure!(
            (2..=8).contains(&rows),
            "gemv_fp8_rows requires 2..=8 rows, got {rows}"
        );
        ensure!(k > 0 && k.is_multiple_of(16));
        ensure!(
            w.len() == n * k && scale.len() == n && x.len() == rows * k && out.len() == rows * n
        );
        let rows_i = i32::try_from(rows)?;
        let n_i = i32::try_from(n)?;
        let k_i = i32::try_from(k)?;
        let (block_dim, warps) = if n <= 1024 {
            (32u32, 1usize)
        } else {
            (BLOCK_128, 4usize)
        };
        // SAFETY: dimensions validated above.
        unsafe {
            stream
                .launch_builder(&self.gemv_fp8_rows)
                .arg(w)
                .arg(scale)
                .arg(&x)
                .arg(&mut out)
                .arg(&rows_i)
                .arg(&n_i)
                .arg(&k_i)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(n.div_ceil(warps))?, 1, 1),
                    block_dim: (block_dim, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Small-N (`n <= 64`), small-batch (`rows in 1..=8`) BF16 GEMV with bit-exact reduction
    /// order across `rows = 1..=8`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn tiny_gemv_bf16_rows(
        &self,
        stream: &Arc<CudaStream>,
        w: &CudaSlice<bf16>,
        x: &impl DeviceIn<bf16>,
        out: &mut impl DeviceOut<bf16>,
        rows: usize,
        n: usize,
        k: usize,
    ) -> anyhow::Result<()> {
        let x = x.view();
        let mut out = out.view_mut();
        ensure!(
            (1..=8).contains(&rows),
            "tiny_gemv_bf16_rows requires 1..=8 rows, got {rows}"
        );
        ensure!(k > 0 && k.is_multiple_of(8));
        ensure!(w.len() == n * k && x.len() == rows * k && out.len() == rows * n);
        let rows_i = i32::try_from(rows)?;
        let n_i = i32::try_from(n)?;
        let k_i = i32::try_from(k)?;
        // SAFETY: dimensions validated above.
        unsafe {
            stream
                .launch_builder(&self.tiny_gemv_bf16_rows)
                .arg(w)
                .arg(&x)
                .arg(&mut out)
                .arg(&rows_i)
                .arg(&n_i)
                .arg(&k_i)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(n)?, 1, 1),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Gathers token embeddings from `embed` without HC expansion (`[rows, hidden]`).
    pub fn embed_only(
        &self,
        stream: &Arc<CudaStream>,
        embed: &impl DeviceIn<bf16>,
        token_ids: &impl DeviceIn<u32>,
        out: &mut impl DeviceOut<bf16>,
        rows: usize,
        hidden: usize,
    ) -> anyhow::Result<()> {
        let embed = embed.view();
        let token_ids = token_ids.view();
        let mut out = out.view_mut();
        ensure!(out.len() >= rows * hidden);
        let rows_i = i32::try_from(rows)?;
        let hidden_i = i32::try_from(hidden)?;
        // SAFETY: shapes validated above.
        unsafe {
            stream
                .launch_builder(&self.embed_only)
                .arg(&embed)
                .arg(&token_ids)
                .arg(&mut out)
                .arg(&rows_i)
                .arg(&hidden_i)
                .launch(LaunchConfig {
                    grid_dim: (
                        u32::try_from(rows)?,
                        u32::try_from(hidden.div_ceil(BLOCK_256 as usize))?,
                        1,
                    ),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Fuses MTP projected hidden streams (`[rows, hc_count, hidden]`) + projected embedding (`[rows, hidden]`).
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn mtp_fuse_add(
        &self,
        stream: &Arc<CudaStream>,
        h_proj: &impl DeviceIn<bf16>,
        e_proj: &impl DeviceIn<bf16>,
        out: &mut impl DeviceOut<bf16>,
        rows: usize,
        hidden: usize,
        hc_count: usize,
    ) -> anyhow::Result<()> {
        let h_proj = h_proj.view();
        let e_proj = e_proj.view();
        let mut out = out.view_mut();
        let hc_hidden = hc_count * hidden;
        let rows_i = i32::try_from(rows)?;
        let hidden_i = i32::try_from(hidden)?;
        let hc_i = i32::try_from(hc_count)?;
        // SAFETY: shapes checked by caller.
        unsafe {
            stream
                .launch_builder(&self.mtp_fuse_add)
                .arg(&h_proj)
                .arg(&e_proj)
                .arg(&mut out)
                .arg(&rows_i)
                .arg(&hidden_i)
                .arg(&hc_i)
                .launch(LaunchConfig {
                    grid_dim: (
                        u32::try_from(rows)?,
                        u32::try_from(hc_hidden.div_ceil(BLOCK_256 as usize))?,
                        1,
                    ),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Per-row FP8 routed experts + shared expert fusion for MTP (`rows >= 1`).
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the MTP expert kernel arguments"
    )]
    pub fn mtp_experts_fp8(
        &self,
        stream: &Arc<CudaStream>,
        x: &impl DeviceIn<bf16>,
        topk_ids: &CudaSlice<i32>,
        topk_weights: &CudaSlice<f32>,
        gate_q: &CudaSlice<u8>,
        gate_s: &CudaSlice<f32>,
        up_q: &CudaSlice<u8>,
        up_s: &CudaSlice<f32>,
        down_q: &CudaSlice<u8>,
        down_s: &CudaSlice<f32>,
        mid: &mut CudaSlice<bf16>,
        shared_out: &impl DeviceIn<bf16>,
        shared_gate: &impl DeviceIn<bf16>,
        out: &mut impl DeviceOut<bf16>,
        rows: usize,
        top_k: usize,
        inter: usize,
        hidden: usize,
    ) -> anyhow::Result<()> {
        let x = x.view();
        let shared_out = shared_out.view();
        let shared_gate = shared_gate.view();
        let mut out = out.view_mut();
        let rows_i = i32::try_from(rows)?;
        let tk_i = i32::try_from(top_k)?;
        let inter_i = i32::try_from(inter)?;
        let hidden_i = i32::try_from(hidden)?;
        // SAFETY: shapes validated by MTP loader/model allocation.
        unsafe {
            stream
                .launch_builder(&self.mtp_experts_gate_up_fp8)
                .arg(&x)
                .arg(topk_ids)
                .arg(gate_q)
                .arg(gate_s)
                .arg(up_q)
                .arg(up_s)
                .arg(&mut *mid)
                .arg(&rows_i)
                .arg(&tk_i)
                .arg(&inter_i)
                .arg(&hidden_i)
                .launch(LaunchConfig {
                    grid_dim: (
                        u32::try_from(rows * top_k)?,
                        u32::try_from(inter.div_ceil(4))?,
                        1,
                    ),
                    block_dim: (BLOCK_128, 1, 1),
                    shared_mem_bytes: 0,
                })?;
            stream
                .launch_builder(&self.mtp_experts_down_combine_fp8)
                .arg(&*mid)
                .arg(topk_ids)
                .arg(topk_weights)
                .arg(down_q)
                .arg(down_s)
                .arg(&shared_out)
                .arg(&shared_gate)
                .arg(&mut out)
                .arg(&rows_i)
                .arg(&tk_i)
                .arg(&inter_i)
                .arg(&hidden_i)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(rows)?, u32::try_from(hidden.div_ceil(4))?, 1),
                    block_dim: (BLOCK_128, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Batched greedy argmax over `[rows, vocab]` BF16 logits into `out_ids[rows]`.
    pub fn argmax_bf16_rows(
        &self,
        stream: &Arc<CudaStream>,
        logits: &impl DeviceIn<bf16>,
        out_ids: &mut impl DeviceOut<u32>,
        rows: usize,
        vocab: usize,
    ) -> anyhow::Result<()> {
        let logits = logits.view();
        let mut out_ids = out_ids.view_mut();
        let rows_i = i32::try_from(rows)?;
        let vocab_i = i32::try_from(vocab)?;
        // SAFETY: `logits` has `rows * vocab` elements and `out_ids` has >= `rows`.
        unsafe {
            stream
                .launch_builder(&self.argmax_bf16_rows)
                .arg(&logits)
                .arg(&mut out_ids)
                .arg(&rows_i)
                .arg(&vocab_i)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(rows)?, 1, 1),
                    block_dim: (1024, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Read-only PLE gather (does NOT mutate `token_hist`; used during speculative verify).
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn ple_gather_fp8_readonly(
        &self,
        stream: &Arc<CudaStream>,
        ple_table: &impl DeviceIn<u8>,
        ple_weight_scale: f32,
        token_ids: &impl DeviceIn<u32>,
        token_hist: &CudaSlice<i64>,
        multipliers: &CudaSlice<i64>,
        head_vocab_sizes: &CudaSlice<i64>,
        head_offsets: &CudaSlice<i64>,
        out: &mut impl DeviceOut<bf16>,
        rows: usize,
        heads_per_ngram: usize,
        ple_head_dim: usize,
        eos_id: i64,
    ) -> anyhow::Result<()> {
        let ple_table = ple_table.view();
        let token_ids = token_ids.view();
        let mut out = out.view_mut();
        let ngram_heads = 2 * heads_per_ngram;
        let rows_i = i32::try_from(rows)?;
        let hpn_i = i32::try_from(heads_per_ngram)?;
        let phd_i = i32::try_from(ple_head_dim)?;
        // SAFETY: UVA host-mapped table and device buffers are valid for `stream`.
        unsafe {
            stream
                .launch_builder(&self.ple_gather_fp8)
                .arg(&ple_table)
                .arg(&ple_weight_scale)
                .arg(&token_ids)
                .arg(token_hist)
                .arg(multipliers)
                .arg(head_vocab_sizes)
                .arg(head_offsets)
                .arg(&mut out)
                .arg(&rows_i)
                .arg(&hpn_i)
                .arg(&phd_i)
                .arg(&eos_id)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(rows)?, u32::try_from(ngram_heads)?, 1),
                    block_dim: (u32::try_from(ple_head_dim)?, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Read-only verify variant of PLE dilated causal conv1d + residual add.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn ple_dilated_conv_add_verify(
        &self,
        stream: &Arc<CudaStream>,
        hidden_states: &mut impl DeviceOut<bf16>,
        gated_value: &impl DeviceIn<bf16>,
        x_normed: &impl DeviceIn<bf16>,
        weight: &CudaSlice<bf16>,
        conv_in: &CudaSlice<bf16>,
        conv_hist: &mut CudaSlice<bf16>,
        rows: usize,
        channels: usize,
    ) -> anyhow::Result<()> {
        let mut hidden_states = hidden_states.view_mut();
        let gated_value = gated_value.view();
        let x_normed = x_normed.view();
        let rows_i = i32::try_from(rows)?;
        let ch_i = i32::try_from(channels)?;
        // SAFETY: buffer shapes validated by model allocation.
        unsafe {
            stream
                .launch_builder(&self.ple_dilated_conv_add_verify)
                .arg(&mut hidden_states)
                .arg(&gated_value)
                .arg(&x_normed)
                .arg(weight)
                .arg(conv_in)
                .arg(conv_hist)
                .arg(&rows_i)
                .arg(&ch_i)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(channels.div_ceil(BLOCK_256 as usize))?, 1, 1),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Read-only verify variant of GDN conv1d + SiLU, saving post-token conv states to `conv_hist`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn gdn_conv1d_silu_verify(
        &self,
        stream: &Arc<CudaStream>,
        x: &impl DeviceIn<bf16>,
        weight: &CudaSlice<bf16>,
        conv_in: &CudaSlice<bf16>,
        conv_hist: &mut CudaSlice<bf16>,
        out: &mut impl DeviceOut<bf16>,
        rows: usize,
        channels: usize,
    ) -> anyhow::Result<()> {
        let x = x.view();
        let mut out = out.view_mut();
        let rows_i = i32::try_from(rows)?;
        let ch_i = i32::try_from(channels)?;
        // SAFETY: buffer shapes validated by model allocation.
        unsafe {
            stream
                .launch_builder(&self.gdn_conv1d_silu_verify)
                .arg(&x)
                .arg(weight)
                .arg(conv_in)
                .arg(conv_hist)
                .arg(&mut out)
                .arg(&rows_i)
                .arg(&ch_i)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(channels.div_ceil(BLOCK_256 as usize))?, 1, 1),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Read-only verify variant of GDN recurrence, saving post-token states to `state_hist`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn gdn_recurrence_verify(
        &self,
        stream: &Arc<CudaStream>,
        conv_qkv: &impl DeviceIn<bf16>,
        b_in: &impl DeviceIn<bf16>,
        a_in: &impl DeviceIn<bf16>,
        a_log: &CudaSlice<f32>,
        dt_bias: &CudaSlice<f32>,
        state_in: &CudaSlice<f32>,
        state_hist: &mut CudaSlice<f32>,
        core_out: &mut impl DeviceOut<bf16>,
        rows: usize,
        key_heads: usize,
        value_heads: usize,
    ) -> anyhow::Result<()> {
        let conv_qkv = conv_qkv.view();
        let b_in = b_in.view();
        let a_in = a_in.view();
        let mut core_out = core_out.view_mut();
        let rows_i = i32::try_from(rows)?;
        let key_heads_i = i32::try_from(key_heads)?;
        let value_heads_i = i32::try_from(value_heads)?;
        // SAFETY: buffer shapes validated by model allocation.
        unsafe {
            stream
                .launch_builder(&self.gdn_recurrence_verify)
                .arg(&conv_qkv)
                .arg(&b_in)
                .arg(&a_in)
                .arg(a_log)
                .arg(dt_bias)
                .arg(state_in)
                .arg(state_hist)
                .arg(&mut core_out)
                .arg(&rows_i)
                .arg(&key_heads_i)
                .arg(&value_heads_i)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(value_heads * 4)?, 1, 1),
                    block_dim: (BLOCK_128, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Read-only verify variant of QSA indexer (saves post-token `idx_tail` snapshots).
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the QSA indexer kernel arguments"
    )]
    pub fn qsa_indexer_verify(
        &self,
        stream: &Arc<CudaStream>,
        idx_qk: &impl DeviceIn<bf16>,
        q_ln_w: &CudaSlice<bf16>,
        k_ln_w: &CudaSlice<bf16>,
        q_idx: &mut CudaSlice<bf16>,
        idx_tail_in: &CudaSlice<bf16>,
        idx_tail_hist: &mut CudaSlice<bf16>,
        k_comp_cache: &mut CudaSlice<bf16>,
        selected_groups: &mut CudaSlice<i32>,
        score_scratch: &mut CudaSlice<f32>,
        start_pos_dev: &CudaSlice<i32>,
        rows: usize,
        group_budget: usize,
        max_groups: usize,
        eps: f32,
        rope_theta: f32,
        run_select: bool,
    ) -> anyhow::Result<()> {
        let idx_qk = idx_qk.view();
        let rows_i = i32::try_from(rows)?;
        let gb_i = i32::try_from(group_budget)?;
        let mg_i = i32::try_from(max_groups)?;
        // SAFETY: shapes validated by model allocation.
        unsafe {
            stream
                .launch_builder(&self.qsa_indexer_prep_q)
                .arg(&idx_qk)
                .arg(q_ln_w)
                .arg(&mut *q_idx)
                .arg(start_pos_dev)
                .arg(&rows_i)
                .arg(&eps)
                .arg(&rope_theta)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(rows * 4)?, 1, 1),
                    block_dim: (BLOCK_128, 1, 1),
                    shared_mem_bytes: 0,
                })?;
            stream
                .launch_builder(&self.qsa_indexer_update_k_verify)
                .arg(&idx_qk)
                .arg(k_ln_w)
                .arg(idx_tail_in)
                .arg(idx_tail_hist)
                .arg(&mut *k_comp_cache)
                .arg(start_pos_dev)
                .arg(&rows_i)
                .arg(&eps)
                .arg(&rope_theta)
                .launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (BLOCK_128, 1, 1),
                    shared_mem_bytes: 0,
                })?;
            if run_select {
                stream
                    .launch_builder(&self.qsa_indexer_select)
                    .arg(&*q_idx)
                    .arg(&*k_comp_cache)
                    .arg(selected_groups)
                    .arg(score_scratch)
                    .arg(start_pos_dev)
                    .arg(&rows_i)
                    .arg(&gb_i)
                    .arg(&mg_i)
                    .launch(LaunchConfig {
                        grid_dim: (u32::try_from(rows)?, 1, 1),
                        block_dim: (BLOCK_256, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
        }
        Ok(())
    }
}
