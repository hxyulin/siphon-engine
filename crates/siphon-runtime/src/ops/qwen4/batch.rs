//! Qwen 4 multi-slot batched PLE, GDN, QSA, and verify operator launchers.

use super::*;

impl Qwen4Ops {
    /// Multi-slot batched PLE gather (BF16) + history update across `batch` independent sequences.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the batched PLE gather + update CUDA kernel signatures"
    )]
    pub fn ple_gather_bf16_batch(
        &self,
        stream: &Arc<CudaStream>,
        ple_table: &impl DeviceIn<bf16>,
        token_ids: &impl DeviceIn<u32>,
        hist_ptrs: &CudaSlice<u64>,
        slot_ids: &CudaSlice<i32>,
        multipliers: &CudaSlice<i64>,
        head_vocab_sizes: &CudaSlice<i64>,
        head_offsets: &CudaSlice<i64>,
        out: &mut impl DeviceOut<bf16>,
        batch: usize,
        heads_per_ngram: usize,
        ple_head_dim: usize,
        eos_id: i64,
    ) -> anyhow::Result<()> {
        let ple_table = ple_table.view();
        let token_ids = token_ids.view();
        let mut out = out.view_mut();
        let ngram_heads = 2 * heads_per_ngram;
        let batch_i = i32::try_from(batch)?;
        let hpn_i = i32::try_from(heads_per_ngram)?;
        let hd_i = i32::try_from(ple_head_dim)?;
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(batch)?, u32::try_from(ngram_heads)?, 1),
            block_dim: (u32::try_from(ple_head_dim)?, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: `ple_table` is UVA host-mapped, `hist_ptrs` holds valid per-slot device pointers.
        unsafe {
            stream
                .launch_builder(&self.ple_gather_bf16_batch)
                .arg(&ple_table)
                .arg(&token_ids)
                .arg(hist_ptrs)
                .arg(slot_ids)
                .arg(multipliers)
                .arg(head_vocab_sizes)
                .arg(head_offsets)
                .arg(&mut out)
                .arg(&batch_i)
                .arg(&hpn_i)
                .arg(&hd_i)
                .arg(&eos_id)
                .launch(cfg)?;
            stream
                .launch_builder(&self.ple_update_hist_batch)
                .arg(&token_ids)
                .arg(hist_ptrs)
                .arg(slot_ids)
                .arg(&batch_i)
                .launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (u32::try_from(batch.next_multiple_of(32).min(256))?, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Multi-slot batched PLE dilated depthwise conv1d + SiLU + residual add.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the batched PLE dilated conv CUDA kernel signature"
    )]
    pub fn ple_dilated_conv_add_batch(
        &self,
        stream: &Arc<CudaStream>,
        hidden_states: &mut impl DeviceOut<bf16>,
        gated_value: &impl DeviceIn<bf16>,
        x_normed: &impl DeviceIn<bf16>,
        weight: &CudaSlice<bf16>,
        conv_ptrs: &CudaSlice<u64>,
        slot_ids: &CudaSlice<i32>,
        batch: usize,
        channels: usize,
    ) -> anyhow::Result<()> {
        let mut hidden_states = hidden_states.view_mut();
        let gated_value = gated_value.view();
        let x_normed = x_normed.view();
        let batch_i = i32::try_from(batch)?;
        let ch_i = i32::try_from(channels)?;
        let cfg = LaunchConfig {
            grid_dim: (
                u32::try_from(batch)?,
                u32::try_from(channels.div_ceil(BLOCK_256 as usize))?,
                1,
            ),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: per-slot conv buffers sized `[9, channels]`.
        unsafe {
            stream
                .launch_builder(&self.ple_dilated_conv_add_batch)
                .arg(&mut hidden_states)
                .arg(&gated_value)
                .arg(&x_normed)
                .arg(weight)
                .arg(conv_ptrs)
                .arg(slot_ids)
                .arg(&batch_i)
                .arg(&ch_i)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// Multi-slot batched Gated DeltaNet depthwise conv1d + SiLU (PDL).
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the batched GDN conv CUDA kernel signature"
    )]
    pub fn gdn_conv1d_silu_batch(
        &self,
        stream: &Arc<CudaStream>,
        x: &impl DeviceIn<bf16>,
        weight: &CudaSlice<bf16>,
        conv_ptrs: &CudaSlice<u64>,
        slot_ids: &CudaSlice<i32>,
        out: &mut impl DeviceOut<bf16>,
        batch: usize,
        channels: usize,
    ) -> anyhow::Result<()> {
        let x = x.view();
        let mut out = out.view_mut();
        let cfg = if channels.is_multiple_of(8) {
            LaunchConfig {
                grid_dim: (
                    u32::try_from((channels / 8).div_ceil(64))?,
                    u32::try_from(batch)?,
                    1,
                ),
                block_dim: (64, 1, 1),
                shared_mem_bytes: 0,
            }
        } else {
            LaunchConfig {
                grid_dim: (
                    u32::try_from(channels.div_ceil(BLOCK_256 as usize))?,
                    u32::try_from(batch)?,
                    1,
                ),
                block_dim: (BLOCK_256, 1, 1),
                shared_mem_bytes: 0,
            }
        };
        let mut args = KernelArgs::default();
        args.ptr(&x, stream)
            .ptr(weight, stream)
            .ptr(conv_ptrs, stream)
            .ptr(slot_ids, stream)
            .ptr_mut(&mut out, stream)
            .i32(i32::try_from(batch)?)
            .i32(i32::try_from(channels)?);
        // SAFETY: per-slot conv buffers sized `[3, channels]`; only read-only weight preloaded before `pdl_wait()`.
        unsafe {
            args.launch_pdl(stream, &self.gdn_conv1d_silu_batch, cfg)?;
        }
        Ok(())
    }

    /// Multi-slot batched Gated DeltaNet exact F32 recurrence (1 step per slot, PDL, bit-exact with B=1).
    #[expect(
        clippy::similar_names,
        clippy::too_many_arguments,
        reason = "mirrors the batched GDN recurrence CUDA kernel signature"
    )]
    pub fn gdn_recurrence_batch(
        &self,
        stream: &Arc<CudaStream>,
        conv_qkv: &impl DeviceIn<bf16>,
        b_in: &impl DeviceIn<bf16>,
        a_in: &impl DeviceIn<bf16>,
        a_log: &CudaSlice<f32>,
        dt_bias: &CudaSlice<f32>,
        state_ptrs: &CudaSlice<u64>,
        slot_ids: &CudaSlice<i32>,
        core_out: &mut impl DeviceOut<bf16>,
        batch: usize,
        num_k_heads: usize,
        num_v_heads: usize,
    ) -> anyhow::Result<()> {
        let conv_qkv = conv_qkv.view();
        let b_in = b_in.view();
        let a_in = a_in.view();
        let mut core_out = core_out.view_mut();
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(num_v_heads * 4)?, u32::try_from(batch)?, 1),
            block_dim: (BLOCK_128, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = KernelArgs::default();
        args.ptr(&conv_qkv, stream)
            .ptr(&b_in, stream)
            .ptr(&a_in, stream)
            .ptr(a_log, stream)
            .ptr(dt_bias, stream)
            .ptr(state_ptrs, stream)
            .ptr(slot_ids, stream)
            .ptr_mut(&mut core_out, stream)
            .i32(i32::try_from(batch)?)
            .i32(i32::try_from(num_k_heads)?)
            .i32(i32::try_from(num_v_heads)?);
        // SAFETY: per-slot states sized `[num_v_heads, 128, 128]`; only read-only `a_log`/`dt_bias`
        // are preloaded before `pdl_wait()`.
        unsafe {
            args.launch_pdl(stream, &self.gdn_recurrence_batch, cfg)?;
        }
        Ok(())
    }

    /// Multi-slot batched QSA KV prep (BF16 KV cache).
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the batched QSA KV prep CUDA kernel signature"
    )]
    pub fn qsa_prep_kv_batch(
        &self,
        stream: &Arc<CudaStream>,
        q_proj_out: &impl DeviceIn<bf16>,
        k_proj_out: &impl DeviceIn<bf16>,
        v_proj_out: &impl DeviceIn<bf16>,
        q_norm_w: &CudaSlice<bf16>,
        k_norm_w: &CudaSlice<bf16>,
        q_out: &mut impl DeviceOut<bf16>,
        gate_out: &mut impl DeviceOut<bf16>,
        k_ptrs: &CudaSlice<u64>,
        v_ptrs: &CudaSlice<u64>,
        slot_ids: &CudaSlice<i32>,
        positions: &CudaSlice<i32>,
        rope_deltas: Option<&CudaSlice<i32>>,
        batch: usize,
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
                u32::try_from(batch)?,
                u32::try_from(num_q_heads + num_kv_heads)?,
                1,
            ),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        let batch_i = i32::try_from(batch)?;
        let nq_i = i32::try_from(num_q_heads)?;
        let nkv_i = i32::try_from(num_kv_heads)?;
        let rd_addr = rope_deltas.map_or(0u64, |r| r.device_ptr(stream).0);
        // SAFETY: per-slot KV caches have capacity > `positions[r]`.
        unsafe {
            stream
                .launch_builder(&self.qsa_prep_kv_batch)
                .arg(&q_proj_out)
                .arg(&k_proj_out)
                .arg(&v_proj_out)
                .arg(q_norm_w)
                .arg(k_norm_w)
                .arg(&mut q_out)
                .arg(&mut gate_out)
                .arg(k_ptrs)
                .arg(v_ptrs)
                .arg(slot_ids)
                .arg(positions)
                .arg(&rd_addr)
                .arg(&batch_i)
                .arg(&nq_i)
                .arg(&nkv_i)
                .arg(&eps)
                .arg(&rope_theta)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// Multi-slot batched QSA KV prep (FP8 KV cache).
    #[expect(
        clippy::similar_names,
        clippy::too_many_arguments,
        reason = "mirrors the batched QSA FP8 KV prep CUDA kernel signature"
    )]
    pub fn qsa_prep_kv_fp8_batch(
        &self,
        stream: &Arc<CudaStream>,
        q_proj_out: &impl DeviceIn<bf16>,
        k_proj_out: &impl DeviceIn<bf16>,
        v_proj_out: &impl DeviceIn<bf16>,
        q_norm_w: &CudaSlice<bf16>,
        k_norm_w: &CudaSlice<bf16>,
        q_out: &mut impl DeviceOut<bf16>,
        gate_out: &mut impl DeviceOut<bf16>,
        k_q_ptrs: &CudaSlice<u64>,
        k_s_ptrs: &CudaSlice<u64>,
        v_q_ptrs: &CudaSlice<u64>,
        v_s_ptrs: &CudaSlice<u64>,
        slot_ids: &CudaSlice<i32>,
        positions: &CudaSlice<i32>,
        rope_deltas: Option<&CudaSlice<i32>>,
        batch: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        eps: f32,
        rope_theta: f32,
    ) -> anyhow::Result<()> {
        self.qsa_prep_kv_quant_batch(
            stream,
            q_proj_out,
            k_proj_out,
            v_proj_out,
            q_norm_w,
            k_norm_w,
            q_out,
            gate_out,
            k_q_ptrs,
            k_s_ptrs,
            v_q_ptrs,
            v_s_ptrs,
            slot_ids,
            positions,
            rope_deltas,
            batch,
            num_q_heads,
            num_kv_heads,
            eps,
            rope_theta,
            false,
        )
    }

    /// Multi-slot batched QSA KV prep for per-32-element NVFP4 (E2M1) host/GPU caches.
    #[expect(
        clippy::too_many_arguments,
        clippy::similar_names,
        reason = "mirrors the batched QSA KV prep CUDA kernel signature"
    )]
    pub fn qsa_prep_kv_nvfp4_batch(
        &self,
        stream: &Arc<CudaStream>,
        q_proj_out: &impl DeviceIn<bf16>,
        k_proj_out: &impl DeviceIn<bf16>,
        v_proj_out: &impl DeviceIn<bf16>,
        q_norm_w: &CudaSlice<bf16>,
        k_norm_w: &CudaSlice<bf16>,
        q_out: &mut impl DeviceOut<bf16>,
        gate_out: &mut impl DeviceOut<bf16>,
        k_q_ptrs: &CudaSlice<u64>,
        k_s_ptrs: &CudaSlice<u64>,
        v_q_ptrs: &CudaSlice<u64>,
        v_s_ptrs: &CudaSlice<u64>,
        slot_ids: &CudaSlice<i32>,
        positions: &CudaSlice<i32>,
        rope_deltas: Option<&CudaSlice<i32>>,
        batch: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        eps: f32,
        rope_theta: f32,
    ) -> anyhow::Result<()> {
        self.qsa_prep_kv_quant_batch(
            stream,
            q_proj_out,
            k_proj_out,
            v_proj_out,
            q_norm_w,
            k_norm_w,
            q_out,
            gate_out,
            k_q_ptrs,
            k_s_ptrs,
            v_q_ptrs,
            v_s_ptrs,
            slot_ids,
            positions,
            rope_deltas,
            batch,
            num_q_heads,
            num_kv_heads,
            eps,
            rope_theta,
            true,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::similar_names,
        reason = "shared batched QSA KV prep launcher for FP8 and NVFP4"
    )]
    pub(super) fn qsa_prep_kv_quant_batch(
        &self,
        stream: &Arc<CudaStream>,
        q_proj_out: &impl DeviceIn<bf16>,
        k_proj_out: &impl DeviceIn<bf16>,
        v_proj_out: &impl DeviceIn<bf16>,
        q_norm_w: &CudaSlice<bf16>,
        k_norm_w: &CudaSlice<bf16>,
        q_out: &mut impl DeviceOut<bf16>,
        gate_out: &mut impl DeviceOut<bf16>,
        k_q_ptrs: &CudaSlice<u64>,
        k_s_ptrs: &CudaSlice<u64>,
        v_q_ptrs: &CudaSlice<u64>,
        v_s_ptrs: &CudaSlice<u64>,
        slot_ids: &CudaSlice<i32>,
        positions: &CudaSlice<i32>,
        rope_deltas: Option<&CudaSlice<i32>>,
        batch: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        eps: f32,
        rope_theta: f32,
        nvfp4: bool,
    ) -> anyhow::Result<()> {
        let q_proj_out = q_proj_out.view();
        let k_proj_out = k_proj_out.view();
        let v_proj_out = v_proj_out.view();
        let mut q_out = q_out.view_mut();
        let mut gate_out = gate_out.view_mut();
        let cfg = LaunchConfig {
            grid_dim: (
                u32::try_from(batch)?,
                u32::try_from(num_q_heads + num_kv_heads)?,
                1,
            ),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        let batch_i = i32::try_from(batch)?;
        let nq_i = i32::try_from(num_q_heads)?;
        let nkv_i = i32::try_from(num_kv_heads)?;
        let func = if nvfp4 {
            &self.qsa_prep_kv_nvfp4_batch
        } else {
            &self.qsa_prep_kv_fp8_batch
        };
        let rd_addr = rope_deltas.map_or(0u64, |r| r.device_ptr(stream).0);
        // SAFETY: per-slot quantized KV caches have capacity > `positions[r]`.
        unsafe {
            let mut args = KernelArgs::default();
            args.ptr(&q_proj_out, stream)
                .ptr(&k_proj_out, stream)
                .ptr(&v_proj_out, stream)
                .ptr(q_norm_w, stream)
                .ptr(k_norm_w, stream)
                .ptr_mut(&mut q_out, stream)
                .ptr_mut(&mut gate_out, stream)
                .ptr(k_q_ptrs, stream)
                .ptr(k_s_ptrs, stream)
                .ptr(v_q_ptrs, stream)
                .ptr(v_s_ptrs, stream)
                .ptr(slot_ids, stream)
                .ptr(positions, stream)
                .u64(rd_addr)
                .i32(batch_i)
                .i32(nq_i)
                .i32(nkv_i)
                .f32(eps)
                .f32(rope_theta);
            args.launch_pdl(stream, func, cfg)?;
        }
        Ok(())
    }

    /// Multi-slot batched QSA indexer (query prep + key tail/group compression + optional top-k).
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the batched QSA indexer CUDA kernels"
    )]
    pub fn qsa_indexer_batch(
        &self,
        stream: &Arc<CudaStream>,
        idx_qk: &impl DeviceIn<bf16>,
        q_ln_w: &CudaSlice<bf16>,
        k_ln_w: &CudaSlice<bf16>,
        q_idx: &mut CudaSlice<bf16>,
        tail_ptrs: &CudaSlice<u64>,
        k_comp_ptrs: &CudaSlice<u64>,
        selected_groups: &mut CudaSlice<i32>,
        score_scratch: &mut CudaSlice<f32>,
        slot_ids: &CudaSlice<i32>,
        positions: &CudaSlice<i32>,
        rope_deltas: Option<&CudaSlice<i32>>,
        batch: usize,
        group_budget: usize,
        max_groups: usize,
        eps: f32,
        rope_theta: f32,
        run_select: bool,
        idx_fp8: bool,
    ) -> anyhow::Result<()> {
        let idx_qk = idx_qk.view();
        let batch_i = i32::try_from(batch)?;
        let gb_i = i32::try_from(group_budget)?;
        let mg_i = i32::try_from(max_groups)?;
        let rd_addr = rope_deltas.map_or(0u64, |r| r.device_ptr(stream).0);
        let uk_fn = if idx_fp8 {
            &self.qsa_indexer_update_k_batch_fp8
        } else {
            &self.qsa_indexer_update_k_batch
        };
        let score_fn = if idx_fp8 {
            &self.qsa_indexer_score_batch_fp8
        } else {
            &self.qsa_indexer_score_batch
        };
        // SAFETY: per-slot indexer caches sized for `max_groups`.
        unsafe {
            let mut uk_args = KernelArgs::default();
            uk_args
                .ptr(&idx_qk, stream)
                .ptr(k_ln_w, stream)
                .ptr(tail_ptrs, stream)
                .ptr(k_comp_ptrs, stream)
                .ptr(slot_ids, stream)
                .ptr(positions, stream)
                .u64(rd_addr)
                .i32(batch_i)
                .f32(eps)
                .f32(rope_theta);
            uk_args.launch_pdl(
                stream,
                uk_fn,
                LaunchConfig {
                    grid_dim: (u32::try_from(batch)?, 1, 1),
                    block_dim: (BLOCK_128, 1, 1),
                    shared_mem_bytes: 0,
                },
            )?;
            if run_select {
                let mut pq_args = KernelArgs::default();
                pq_args
                    .ptr(&idx_qk, stream)
                    .ptr(q_ln_w, stream)
                    .ptr_mut(&mut *q_idx, stream)
                    .ptr(positions, stream)
                    .u64(rd_addr)
                    .i32(batch_i)
                    .f32(eps)
                    .f32(rope_theta);
                pq_args.launch_pdl(
                    stream,
                    &self.qsa_indexer_prep_q_batch,
                    LaunchConfig {
                        grid_dim: (u32::try_from(batch * 4)?, 1, 1),
                        block_dim: (BLOCK_128, 1, 1),
                        shared_mem_bytes: 0,
                    },
                )?;
                let g_blocks = max_groups.div_ceil(16).clamp(1, 256);
                let tile_rows = (score_scratch.len() / max_groups.max(1)).clamp(1, batch);
                for row_off in (0..batch).step_by(tile_rows) {
                    let tile = (batch - row_off).min(tile_rows);
                    let row_off_i = i32::try_from(row_off)?;
                    let tile_i = i32::try_from(tile)?;
                    stream
                        .launch_builder(score_fn)
                        .arg(&*q_idx)
                        .arg(k_comp_ptrs)
                        .arg(&mut *score_scratch)
                        .arg(slot_ids)
                        .arg(positions)
                        .arg(&row_off_i)
                        .arg(&tile_i)
                        .arg(&gb_i)
                        .arg(&mg_i)
                        .launch(LaunchConfig {
                            grid_dim: (u32::try_from(g_blocks)?, u32::try_from(tile)?, 1),
                            block_dim: (BLOCK_256, 1, 1),
                            shared_mem_bytes: 0,
                        })?;
                    stream
                        .launch_builder(&self.qsa_indexer_topk_batch)
                        .arg(&*score_scratch)
                        .arg(&mut *selected_groups)
                        .arg(positions)
                        .arg(&row_off_i)
                        .arg(&tile_i)
                        .arg(&gb_i)
                        .arg(&mg_i)
                        .launch(LaunchConfig {
                            grid_dim: (u32::try_from(tile)?, 1, 1),
                            block_dim: (1024, 1, 1),
                            shared_mem_bytes: 0,
                        })?;
                }
            }
        }
        Ok(())
    }

    /// Runs QSA indexer Q-prep + sparse group scoring + top-K selection across `rows` rows
    /// (paired with `qsa_indexer_update_k_batch_verify` or `qsa_indexer_update_k_ragged_batch`).
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the batched QSA indexer select CUDA kernel signature"
    )]
    pub fn qsa_indexer_select_only_batch(
        &self,
        stream: &Arc<CudaStream>,
        idx_qk: &impl DeviceIn<bf16>,
        q_ln_w: &CudaSlice<bf16>,
        q_idx: &mut CudaSlice<bf16>,
        k_comp_ptrs: &CudaSlice<u64>,
        selected_groups: &mut CudaSlice<i32>,
        score_scratch: &mut CudaSlice<f32>,
        slot_ids: &CudaSlice<i32>,
        positions: &CudaSlice<i32>,
        rope_deltas: Option<&CudaSlice<i32>>,
        rows: usize,
        group_budget: usize,
        max_groups: usize,
        eps: f32,
        rope_theta: f32,
        idx_fp8: bool,
    ) -> anyhow::Result<()> {
        let idx_qk = idx_qk.view();
        let rows_i = i32::try_from(rows)?;
        let gb_i = i32::try_from(group_budget)?;
        let mg_i = i32::try_from(max_groups)?;
        let rd_addr = rope_deltas.map_or(0u64, |r| r.device_ptr(stream).0);
        let score_fn = if idx_fp8 {
            &self.qsa_indexer_score_batch_fp8
        } else {
            &self.qsa_indexer_score_batch
        };
        // SAFETY: per-slot indexer caches sized for `max_groups`.
        unsafe {
            let mut pq_args = KernelArgs::default();
            pq_args
                .ptr(&idx_qk, stream)
                .ptr(q_ln_w, stream)
                .ptr_mut(&mut *q_idx, stream)
                .ptr(positions, stream)
                .u64(rd_addr)
                .i32(rows_i)
                .f32(eps)
                .f32(rope_theta);
            pq_args.launch_pdl(
                stream,
                &self.qsa_indexer_prep_q_batch,
                LaunchConfig {
                    grid_dim: (u32::try_from(rows * 4)?, 1, 1),
                    block_dim: (BLOCK_128, 1, 1),
                    shared_mem_bytes: 0,
                },
            )?;
            let g_blocks = max_groups.div_ceil(16).clamp(1, 256);
            let tile_rows = (score_scratch.len() / max_groups.max(1)).clamp(1, rows);
            for row_off in (0..rows).step_by(tile_rows) {
                let tile = (rows - row_off).min(tile_rows);
                let row_off_i = i32::try_from(row_off)?;
                let tile_i = i32::try_from(tile)?;
                stream
                    .launch_builder(score_fn)
                    .arg(&*q_idx)
                    .arg(k_comp_ptrs)
                    .arg(&mut *score_scratch)
                    .arg(slot_ids)
                    .arg(positions)
                    .arg(&row_off_i)
                    .arg(&tile_i)
                    .arg(&gb_i)
                    .arg(&mg_i)
                    .launch(LaunchConfig {
                        grid_dim: (u32::try_from(g_blocks)?, u32::try_from(tile)?, 1),
                        block_dim: (BLOCK_256, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
                stream
                    .launch_builder(&self.qsa_indexer_topk_batch)
                    .arg(&*score_scratch)
                    .arg(&mut *selected_groups)
                    .arg(positions)
                    .arg(&row_off_i)
                    .arg(&tile_i)
                    .arg(&gb_i)
                    .arg(&mg_i)
                    .launch(LaunchConfig {
                        grid_dim: (u32::try_from(tile)?, 1, 1),
                        block_dim: (1024, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
        }
        Ok(())
    }

    /// Multi-slot batched BF16 QSA attention (bit-exact with `qsa_attention`).
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the batched BF16 QSA attention CUDA kernel signature"
    )]
    pub fn qsa_attention_batch(
        &self,
        stream: &Arc<CudaStream>,
        q: &impl DeviceIn<bf16>,
        gate: &impl DeviceIn<bf16>,
        k_ptrs: &CudaSlice<u64>,
        v_ptrs: &CudaSlice<u64>,
        selected_groups: &CudaSlice<i32>,
        attn_out: &mut impl DeviceOut<bf16>,
        slot_ids: &CudaSlice<i32>,
        positions: &CudaSlice<i32>,
        batch: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        group_budget: usize,
    ) -> anyhow::Result<()> {
        let q = q.view();
        let gate = gate.view();
        let mut attn_out = attn_out.view_mut();
        let batch_i = i32::try_from(batch)?;
        let nq_i = i32::try_from(num_q_heads)?;
        let nkv_i = i32::try_from(num_kv_heads)?;
        let gb_i = i32::try_from(group_budget)?;
        // SAFETY: per-slot BF16 KV caches have capacity > `positions[r]`.
        unsafe {
            stream
                .launch_builder(&self.qsa_attention_batch)
                .arg(&q)
                .arg(&gate)
                .arg(k_ptrs)
                .arg(v_ptrs)
                .arg(selected_groups)
                .arg(&mut attn_out)
                .arg(slot_ids)
                .arg(positions)
                .arg(&batch_i)
                .arg(&nq_i)
                .arg(&nkv_i)
                .arg(&gb_i)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(batch)?, u32::try_from(num_q_heads)?, 1),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Adaptive KV split count for batched FP8/NVFP4 QSA attention: keeps 64 splits for `B <= 8`
    /// (100% 0-ULP bit-exact with `B = 1`), scales down (`16/8/4`) for `B = 9..63`, and uses the
    /// direct single-split kernel (`1`) for `B >= 64` (eliminating `part_o` traffic and the
    /// `split_reduce_n` launch).
    #[must_use]
    pub const fn batch_qsa_splits(batch: usize) -> usize {
        if batch <= 8 {
            64
        } else if batch <= 16 {
            16
        } else if batch <= 32 {
            8
        } else if batch < 64 {
            4
        } else {
            1
        }
    }

    /// Multi-slot batched FP8 split-KV (or direct single-split for `B >= 64`) GQA8 QSA attention.
    #[expect(
        clippy::similar_names,
        clippy::too_many_arguments,
        reason = "mirrors the batched split-KV FP8 QSA attention CUDA kernel signatures"
    )]
    pub fn qsa_attention_fp8_split_batch(
        &self,
        stream: &Arc<CudaStream>,
        q: &impl DeviceIn<bf16>,
        gate: &impl DeviceIn<bf16>,
        k_q_ptrs: &CudaSlice<u64>,
        k_s_ptrs: &CudaSlice<u64>,
        v_q_ptrs: &CudaSlice<u64>,
        v_s_ptrs: &CudaSlice<u64>,
        selected_groups: &CudaSlice<i32>,
        split: &mut QsaSplitScratch,
        attn_out: &mut impl DeviceOut<bf16>,
        slot_ids: &CudaSlice<i32>,
        positions: &CudaSlice<i32>,
        batch: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        group_budget: usize,
        host_kv: bool,
    ) -> anyhow::Result<()> {
        self.qsa_attention_quant_split_batch(
            stream,
            q,
            gate,
            k_q_ptrs,
            k_s_ptrs,
            v_q_ptrs,
            v_s_ptrs,
            selected_groups,
            split,
            attn_out,
            slot_ids,
            positions,
            batch,
            num_q_heads,
            num_kv_heads,
            group_budget,
            false,
            host_kv,
        )
    }

    /// Multi-slot batched split-KV (or direct single-split for `B >= 64`) NVFP4 (E2M1) QSA
    /// attention reading packed 4-bit KV via coalesced 128B PCIe bursts with on-the-fly
    /// bit-exact E4M3 unpacking.
    #[expect(
        clippy::too_many_arguments,
        clippy::similar_names,
        reason = "mirrors the batched split-KV NVFP4 QSA attention CUDA kernel signatures"
    )]
    pub fn qsa_attention_nvfp4_split_batch(
        &self,
        stream: &Arc<CudaStream>,
        q: &impl DeviceIn<bf16>,
        gate: &impl DeviceIn<bf16>,
        k_q_ptrs: &CudaSlice<u64>,
        k_s_ptrs: &CudaSlice<u64>,
        v_q_ptrs: &CudaSlice<u64>,
        v_s_ptrs: &CudaSlice<u64>,
        selected_groups: &CudaSlice<i32>,
        split: &mut QsaSplitScratch,
        attn_out: &mut impl DeviceOut<bf16>,
        slot_ids: &CudaSlice<i32>,
        positions: &CudaSlice<i32>,
        batch: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        group_budget: usize,
    ) -> anyhow::Result<()> {
        self.qsa_attention_quant_split_batch(
            stream,
            q,
            gate,
            k_q_ptrs,
            k_s_ptrs,
            v_q_ptrs,
            v_s_ptrs,
            selected_groups,
            split,
            attn_out,
            slot_ids,
            positions,
            batch,
            num_q_heads,
            num_kv_heads,
            group_budget,
            true,
            true,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        clippy::similar_names,
        reason = "shared batched split-KV and direct launcher for FP8, FP8-host, and NVFP4-host"
    )]
    pub(super) fn qsa_attention_quant_split_batch(
        &self,
        stream: &Arc<CudaStream>,
        q: &impl DeviceIn<bf16>,
        gate: &impl DeviceIn<bf16>,
        k_q_ptrs: &CudaSlice<u64>,
        k_s_ptrs: &CudaSlice<u64>,
        v_q_ptrs: &CudaSlice<u64>,
        v_s_ptrs: &CudaSlice<u64>,
        selected_groups: &CudaSlice<i32>,
        split: &mut QsaSplitScratch,
        attn_out: &mut impl DeviceOut<bf16>,
        slot_ids: &CudaSlice<i32>,
        positions: &CudaSlice<i32>,
        batch: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        group_budget: usize,
        nvfp4: bool,
        host_kv: bool,
    ) -> anyhow::Result<()> {
        let num_splits = Self::batch_qsa_splits(batch);
        ensure!(
            num_kv_heads > 0 && num_q_heads == num_kv_heads * 8,
            "qsa_attention_quant_split_batch requires GQA ratio 8"
        );
        let q = q.view();
        let gate = gate.view();
        let mut attn_out = attn_out.view_mut();
        let batch_i = i32::try_from(batch)?;
        let nq_i = i32::try_from(num_q_heads)?;
        let nkv_i = i32::try_from(num_kv_heads)?;
        let gb_i = i32::try_from(group_budget)?;
        if num_splits == 1 {
            let direct_fn = if nvfp4 {
                &self.qsa_attention_nvfp4_direct_gqa8_batch
            } else if host_kv {
                &self.qsa_attention_fp8_host_direct_gqa8_batch
            } else {
                &self.qsa_attention_fp8_direct_gqa8_batch
            };
            // SAFETY: per-slot quantized KV caches have capacity > `positions[r]` and `attn_out` holds `batch * num_q_heads * 256` BF16.
            unsafe {
                let mut direct_args = KernelArgs::default();
                direct_args
                    .ptr(&q, stream)
                    .ptr(&gate, stream)
                    .ptr(k_q_ptrs, stream)
                    .ptr(k_s_ptrs, stream)
                    .ptr(v_q_ptrs, stream)
                    .ptr(v_s_ptrs, stream)
                    .ptr(selected_groups, stream)
                    .ptr_mut(&mut attn_out, stream)
                    .ptr(slot_ids, stream)
                    .ptr(positions, stream)
                    .i32(batch_i)
                    .i32(nq_i)
                    .i32(nkv_i)
                    .i32(gb_i);
                direct_args.launch_pdl(
                    stream,
                    direct_fn,
                    LaunchConfig {
                        grid_dim: (u32::try_from(batch)?, u32::try_from(num_kv_heads)?, 1),
                        block_dim: (64, 1, 1),
                        shared_mem_bytes: 0,
                    },
                )?;
            }
            return Ok(());
        }
        let max_row_splits = split.max_rows * QsaSplitScratch::SPLITS;
        ensure!(
            batch * num_splits <= max_row_splits,
            "qsa_attention_quant_split_batch batch={batch} x splits={num_splits} exceeds scratch capacity {max_row_splits}"
        );
        let ns_i = i32::try_from(num_splits)?;
        let attn_fn = if nvfp4 {
            &self.qsa_attention_nvfp4_split_gqa8_batch
        } else if host_kv {
            &self.qsa_attention_fp8_host_split_gqa8_batch
        } else {
            &self.qsa_attention_fp8_split_gqa8_batch
        };
        // SAFETY: per-slot quantized KV caches have capacity > `positions[r]` and `split` sized for `batch * num_splits`.
        unsafe {
            let mut attn_args = KernelArgs::default();
            attn_args
                .ptr(&q, stream)
                .ptr(k_q_ptrs, stream)
                .ptr(k_s_ptrs, stream)
                .ptr(v_q_ptrs, stream)
                .ptr(v_s_ptrs, stream)
                .ptr(selected_groups, stream)
                .ptr_mut(&mut split.part_m, stream)
                .ptr_mut(&mut split.part_l, stream)
                .ptr_mut(&mut split.part_o, stream)
                .ptr(slot_ids, stream)
                .ptr(positions, stream)
                .i32(batch_i)
                .i32(nq_i)
                .i32(nkv_i)
                .i32(gb_i)
                .i32(ns_i);
            attn_args.launch_pdl(
                stream,
                attn_fn,
                LaunchConfig {
                    grid_dim: (
                        u32::try_from(batch)?,
                        u32::try_from(num_kv_heads)?,
                        u32::try_from(num_splits)?,
                    ),
                    block_dim: (64, 1, 1),
                    shared_mem_bytes: 0,
                },
            )?;
            if num_splits == QsaSplitScratch::SPLITS {
                self.laminar.launch_qwen4_qsa_attention_fp8_split_reduce(
                    stream,
                    (u32::try_from(batch)?, u32::try_from(num_q_heads)?, 8),
                    &split.part_m,
                    &split.part_l,
                    &split.part_o,
                    &gate,
                    &mut attn_out,
                    batch_i,
                    nq_i,
                )?;
            } else {
                let red_cfg = LaunchConfig {
                    grid_dim: (u32::try_from(batch)?, u32::try_from(num_q_heads)?, 8),
                    block_dim: (32, 1, 1),
                    shared_mem_bytes: 0,
                };
                let mut red_args = KernelArgs::default();
                red_args
                    .ptr(&split.part_m, stream)
                    .ptr(&split.part_l, stream)
                    .ptr(&split.part_o, stream)
                    .ptr(&gate, stream)
                    .ptr_mut(&mut attn_out, stream)
                    .i32(batch_i)
                    .i32(nq_i)
                    .i32(ns_i);
                red_args.launch_pdl(stream, &self.qsa_attention_fp8_split_reduce_n, red_cfg)?;
            }
        }
        Ok(())
    }

    /// Multi-segment PDL NVFP4-4o6 Tensor Core dense projection (`k in {256, 512, 2048, 4096, 8192}`,
    /// `rows >= 1`, up to 4 segments sharing `x`). Uses exact BF16 scaled E2M1×E4M3 MMA and
    /// preserves bit-exact K-order across `rows = 1`, `2..=8`, `9..=16`, and `> 16`.
    ///
    /// # Errors
    ///
    /// Returns an error if shapes are invalid or the CUDA launch fails.
    pub fn linear_nvfp4_mma_rows(
        &self,
        stream: &Arc<CudaStream>,
        segs: &[(u64, u64, u64, u64, usize)],
        x_ptr: u64,
        rows: usize,
        k: usize,
    ) -> anyhow::Result<()> {
        ensure!(
            rows >= 1 && (1..=4).contains(&segs.len()),
            "linear_nvfp4_mma_rows requires rows >= 1 and 1..=4 segments"
        );
        let (func, block_dim, tile_rows, row_tile) = match (k, rows) {
            (256, 1..=8) => (&self.linear_nvfp4_k256_rows, 32u32, 16usize, 8usize),
            (256, _) => (&self.linear_nvfp4_k256_rows16, 32u32, 16usize, 16usize),
            (512, 1..=8) => (
                &self.laminar.qwen4_linear_nvfp4_k512_rows,
                64u32,
                8usize,
                8usize,
            ),
            (512, _) => (
                &self.laminar.qwen4_linear_nvfp4_k512_rows16,
                BLOCK_128,
                16usize,
                16usize,
            ),
            (2048, 1..=8) => (
                &self.laminar.qwen4_linear_nvfp4_k2048_rows,
                BLOCK_128,
                16usize,
                8usize,
            ),
            (2048, _) => (
                &self.laminar.qwen4_linear_nvfp4_k2048_rows16,
                BLOCK_256,
                16usize,
                16usize,
            ),
            (4096, 1..=8) => (
                &self.laminar.qwen4_linear_nvfp4_k4096_rows,
                BLOCK_128,
                8usize,
                8usize,
            ),
            (4096, _) => (
                &self.laminar.qwen4_linear_nvfp4_k4096_rows16,
                BLOCK_256,
                16usize,
                16usize,
            ),
            (8192, _) => (&self.linear_nvfp4_k8192_rows16, BLOCK_256, 16usize, 16usize),
            _ => anyhow::bail!("linear_nvfp4_mma_rows unsupported k={k}"),
        };
        let total_n: usize = segs.iter().map(|s| s.4).sum();
        let cfg = LaunchConfig {
            grid_dim: (
                u32::try_from(total_n.div_ceil(tile_rows))?,
                u32::try_from(rows.div_ceil(row_tile))?,
                1,
            ),
            block_dim: (block_dim, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = KernelArgs::default();
        for i in 0..4 {
            let (w_ptr, scale_ptr, outer_ptr, o_ptr, out_rows) =
                segs.get(i).copied().unwrap_or((0, 0, 0, 0, 0));
            args.u64(w_ptr)
                .u64(scale_ptr)
                .u64(outer_ptr)
                .u64(o_ptr)
                .i32(i32::try_from(out_rows)?);
        }
        args.u64(x_ptr).i32(i32::try_from(rows)?);
        // SAFETY: callers validate segment device pointers and sizes; kernel preloads only
        // read-only weights/scales before `pdl_wait()`.
        unsafe {
            args.launch_pdl(stream, func, cfg)?;
        }
        Ok(())
    }

    /// PDL fused NVFP4-4o6 shared-expert `gate_proj` + `up_proj` (`[inter, 2048]`) + SwiGLU
    /// (`rows` in `1..=16`).
    ///
    /// # Errors
    ///
    /// Returns an error if shapes are invalid or the CUDA launch fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the fused NVFP4 shared-expert SwiGLU CUDA kernel signature"
    )]
    pub fn shared_gate_up_swiglu_nvfp4_rows(
        &self,
        stream: &Arc<CudaStream>,
        gate_w: &impl DeviceIn<u8>,
        gate_s: &impl DeviceIn<u8>,
        gate_s2: &impl DeviceIn<f32>,
        up_w: &impl DeviceIn<u8>,
        up_s: &impl DeviceIn<u8>,
        up_s2: &impl DeviceIn<f32>,
        x: &impl DeviceIn<bf16>,
        act_out: &mut impl DeviceOut<bf16>,
        rows: usize,
        inter: usize,
    ) -> anyhow::Result<()> {
        ensure!(
            (1..=128).contains(&rows),
            "shared_gate_up_swiglu_nvfp4_rows requires 1..=128 rows"
        );
        if rows <= 8 {
            ensure!(
                gate_w.view().len() >= inter * 1024
                    && gate_s.view().len() >= inter * 128
                    && gate_s2.view().len() >= inter
            );
            ensure!(
                up_w.view().len() >= inter * 1024
                    && up_s.view().len() >= inter * 128
                    && up_s2.view().len() >= inter
            );
            ensure!(x.view().len() >= rows * 2048 && act_out.view_mut().len() >= rows * inter);
            return self.laminar.launch_qwen4_shared_gate_up_swiglu_nvfp4_rows(
                stream,
                (u32::try_from(inter.div_ceil(4))?, 1, 1),
                gate_w,
                gate_s,
                gate_s2,
                up_w,
                up_s,
                up_s2,
                x,
                act_out,
                i32::try_from(rows)?,
                i32::try_from(inter)?,
            );
        }
        let gate_w = gate_w.view();
        let gate_s = gate_s.view();
        let gate_s2 = gate_s2.view();
        let up_w = up_w.view();
        let up_s = up_s.view();
        let up_s2 = up_s2.view();
        let x = x.view();
        let mut act_out = act_out.view_mut();
        ensure!(
            gate_w.len() >= inter * 1024 && gate_s.len() >= inter * 128 && gate_s2.len() >= inter
        );
        ensure!(up_w.len() >= inter * 1024 && up_s.len() >= inter * 128 && up_s2.len() >= inter);
        ensure!(x.len() >= rows * 2048 && act_out.len() >= rows * inter);
        let row_tiles = u32::try_from(rows.div_ceil(16))?;
        self.laminar
            .launch_qwen4_shared_gate_up_swiglu_nvfp4_rows16(
                stream,
                (u32::try_from(inter.div_ceil(4))?, row_tiles, 1),
                &gate_w,
                &gate_s,
                &gate_s2,
                &up_w,
                &up_s,
                &up_s2,
                &x,
                &mut act_out,
                i32::try_from(rows)?,
                i32::try_from(inter)?,
            )
    }

    /// Fused 2-kernel PDL NVFP4-4o6 hyper-connection (`input_mix_down`, optional `block_inject`,
    /// `hc_silu_div`, `input_mix_up`, and `hc_mix`) for `hidden = 2048, hc_count = 4, lr = 256`,
    /// `rows = 1..=16`.
    ///
    /// # Errors
    ///
    /// Returns an error if shapes are invalid or any CUDA launch fails.
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "dispatches fused NVFP4 HC down/reduce/up CUDA kernels across rows<=8 and rows>8"
    )]
    pub fn hc_nvfp4_fused_rows(
        &self,
        stream: &Arc<CudaStream>,
        down_w: &impl DeviceIn<u8>,
        down_s: &impl DeviceIn<u8>,
        down_s2: &impl DeviceIn<f32>,
        up_w: &impl DeviceIn<u8>,
        up_s: &impl DeviceIn<u8>,
        up_s2: &impl DeviceIn<f32>,
        inject_w: Option<&CudaSlice<bf16>>,
        hn: &impl DeviceIn<bf16>,
        partials: &mut CudaSlice<f32>,
        pre_down_buf: &mut CudaSlice<bf16>,
        mixed: &mut impl DeviceOut<bf16>,
        inj_w_out: Option<&mut CudaSlice<f32>>,
        rows: usize,
    ) -> anyhow::Result<()> {
        const HIDDEN: usize = 2048;
        const HC_COUNT: usize = 4;
        const HC_H: usize = HIDDEN * HC_COUNT;
        const LR: usize = 256;
        const SPLITS: usize = 8;

        ensure!(
            (1..=64).contains(&rows),
            "hc_nvfp4_fused_rows requires 1..=64 rows"
        );
        let down_w = down_w.view();
        let down_s = down_s.view();
        let down_s2 = down_s2.view();
        let up_w = up_w.view();
        let up_s = up_s.view();
        let up_s2 = up_s2.view();
        let hn = hn.view();
        let mut mixed = mixed.view_mut();
        ensure!(
            down_w.len() >= LR * (HC_H / 2)
                && down_s.len() >= LR * (HC_H / 16)
                && down_s2.len() >= LR
        );
        ensure!(
            up_w.len() >= HC_H * (LR / 2) && up_s.len() >= HC_H * (LR / 16) && up_s2.len() >= HC_H
        );
        ensure!(hn.len() >= rows * HC_H && mixed.len() >= rows * HIDDEN);

        let has_inj = inject_w.is_some() && inj_w_out.is_some();
        let stride = LR + if has_inj { HC_COUNT } else { 0 };
        ensure!(partials.len() >= SPLITS * rows * stride);
        ensure!(pre_down_buf.len() >= rows * LR);

        let (inj_w_ptr, inj_out_ptr) = match (inject_w, inj_w_out) {
            (Some(iw), Some(io)) => {
                ensure!(iw.len() >= HC_COUNT * HC_H);
                ensure!(io.len() >= rows * HC_COUNT);
                (iw.device_ptr(stream).0, io.device_ptr_mut(stream).0)
            }
            _ => (0u64, 0u64),
        };

        let rows_i = i32::try_from(rows)?;
        let stride_i = i32::try_from(stride)?;
        let (down_fn, down_tiles, row_tiles) = if rows <= 8 {
            (&self.hc_down_splitk_nvfp4_rows, 32u32, 1u32)
        } else {
            (
                &self.hc_down_splitk_nvfp4_rows16,
                16u32,
                u32::try_from(rows.div_ceil(16))?,
            )
        };
        let down_cfg = LaunchConfig {
            grid_dim: (down_tiles + u32::from(has_inj), SPLITS as u32, row_tiles),
            block_dim: (BLOCK_128, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut down_args = KernelArgs::default();
        down_args
            .ptr(&down_w, stream)
            .ptr(&down_s, stream)
            .u64(inj_w_ptr)
            .ptr(&hn, stream)
            .ptr_mut(partials, stream)
            .i32(rows_i)
            .i32(stride_i);
        // SAFETY: buffer shapes validated above; only read-only weights/scales are preloaded before `pdl_wait()`.
        unsafe {
            down_args.launch_pdl(stream, down_fn, down_cfg)?;
        }

        let use_separate_reduce = if crate::gpu::is_sm89_mode() {
            rows >= 4
        } else {
            rows >= 2
        };
        let pre_down_ptr = if use_separate_reduce {
            let red_cfg = LaunchConfig {
                grid_dim: (u32::try_from(rows)?, 1, 1),
                block_dim: (BLOCK_256, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut red_args = KernelArgs::default();
            red_args
                .ptr(&down_s2, stream)
                .ptr(partials, stream)
                .ptr_mut(pre_down_buf, stream)
                .u64(inj_out_ptr)
                .i32(rows_i)
                .i32(stride_i);
            // SAFETY: buffer shapes validated above; only read-only `down_s2` is preloaded before `pdl_wait()`.
            unsafe {
                red_args.launch_pdl(stream, &self.laminar.qwen4_hc_down_reduce_silu, red_cfg)?;
            }
            pre_down_buf.device_ptr(stream).0
        } else {
            0u64
        };

        let up_cfg = if rows > 8 {
            LaunchConfig {
                grid_dim: ((HIDDEN / 16) as u32, row_tiles, 1),
                block_dim: (BLOCK_256, 1, 1),
                shared_mem_bytes: 0,
            }
        } else {
            LaunchConfig {
                grid_dim: ((HIDDEN / 8) as u32, 1, 1),
                block_dim: (BLOCK_128, 1, 1),
                shared_mem_bytes: 0,
            }
        };
        let mut up_args = KernelArgs::default();
        up_args
            .ptr(&up_w, stream)
            .ptr(&up_s, stream)
            .ptr(&up_s2, stream);
        let up_fn = if rows > 8 {
            up_args
                .ptr(pre_down_buf, stream)
                .ptr(&hn, stream)
                .ptr_mut(&mut mixed, stream)
                .i32(rows_i);
            &self.hc_up_mix_nvfp4_rows16
        } else {
            up_args
                .ptr(&down_s2, stream)
                .ptr(partials, stream)
                .u64(pre_down_ptr)
                .ptr(&hn, stream)
                .ptr_mut(&mut mixed, stream)
                .u64(inj_out_ptr)
                .i32(rows_i)
                .i32(stride_i);
            &self.hc_up_mix_nvfp4_rows
        };
        // SAFETY: buffer shapes validated above; only read-only weights/scales are preloaded before `pdl_wait()`.
        unsafe {
            up_args.launch_pdl(stream, up_fn, up_cfg)?;
        }
        Ok(())
    }

    /// Single-stream Gated DeltaNet recurrence with FP16 (`is_bf16 = false`) or BF16
    /// (`is_bf16 = true`) recurrent state storage (updated in FP32 registers, rounded per step).
    ///
    /// # Errors
    ///
    /// Returns an error if dimensions overflow or the CUDA launch fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the GDN recurrence CUDA kernel signature"
    )]
    pub fn gdn_recurrence_u16(
        &self,
        stream: &Arc<CudaStream>,
        conv_qkv: &impl DeviceIn<bf16>,
        b_in: &impl DeviceIn<bf16>,
        a_in: &impl DeviceIn<bf16>,
        a_log: &CudaSlice<f32>,
        dt_bias: &CudaSlice<f32>,
        state: &mut CudaSlice<u16>,
        core_out: &mut impl DeviceOut<bf16>,
        rows: usize,
        key_heads: usize,
        value_heads: usize,
        is_bf16: bool,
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
        let mut args = KernelArgs::default();
        args.ptr(&conv_qkv, stream)
            .ptr(&b_in, stream)
            .ptr(&a_in, stream)
            .ptr(a_log, stream)
            .ptr(dt_bias, stream)
            .ptr_mut(state, stream)
            .ptr_mut(&mut core_out, stream)
            .i32(i32::try_from(rows)?)
            .i32(i32::try_from(key_heads)?)
            .i32(i32::try_from(value_heads)?);
        let func = if is_bf16 {
            &self.gdn_recurrence_bf16
        } else {
            &self.gdn_recurrence_fp16
        };
        // SAFETY: state is `[value_heads, 128, 128]` U16; only read-only `a_log`/`dt_bias` preloaded before `pdl_wait()`.
        unsafe {
            args.launch_pdl(stream, func, cfg)?;
        }
        Ok(())
    }

    /// 3-in-1 single-token decode GDN step: fuses `gdn_conv1d_silu` + `gdn_recurrence_{fp16,bf16}`
    /// + `rms_norm_gated` into one PDL kernel (0-ULP bit-exact with the 3-kernel path).
    ///
    /// # Errors
    ///
    /// Returns an error if shapes are invalid or the CUDA launch fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the fused 3-in-1 GDN decode CUDA kernel signature"
    )]
    pub fn gdn_fused_step_u16(
        &self,
        stream: &Arc<CudaStream>,
        raw_qkv: &impl DeviceIn<bf16>,
        conv_w: &CudaSlice<bf16>,
        conv_state: &mut CudaSlice<bf16>,
        b_in: &impl DeviceIn<bf16>,
        a_in: &impl DeviceIn<bf16>,
        fused_ba: Option<(&impl DeviceIn<bf16>, &CudaSlice<bf16>, &CudaSlice<bf16>)>,
        a_log: &CudaSlice<f32>,
        dt_bias: &CudaSlice<f32>,
        z_in: &impl DeviceIn<bf16>,
        norm_w: &CudaSlice<bf16>,
        state: &mut CudaSlice<u16>,
        core_out: &mut impl DeviceOut<bf16>,
        normed_out: &mut impl DeviceOut<bf16>,
        qk_done: &mut impl DeviceOut<u32>,
        head_done: &mut impl DeviceOut<u32>,
        key_heads: usize,
        value_heads: usize,
        eps: f32,
        use_sigmoid: bool,
        is_bf16: bool,
    ) -> anyhow::Result<()> {
        let raw_qkv = raw_qkv.view();
        let b_in = b_in.view();
        let a_in = a_in.view();
        let z_in = z_in.view();
        let mut core_out = core_out.view_mut();
        let mut normed_out = normed_out.view_mut();
        let mut qk_done = qk_done.view_mut();
        let mut head_done = head_done.view_mut();
        let x_mixed_view = fused_ba.map(|(x, _, _)| x.view());
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(value_heads * 4)?, 1, 1),
            block_dim: (BLOCK_128, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = KernelArgs::default();
        args.ptr(&raw_qkv, stream)
            .ptr(conv_w, stream)
            .ptr_mut(conv_state, stream)
            .ptr(&b_in, stream)
            .ptr(&a_in, stream);
        if let (Some(xm), Some((_, wb, wa))) = (&x_mixed_view, fused_ba) {
            args.ptr(xm, stream).ptr(wb, stream).ptr(wa, stream);
        } else {
            args.u64(0).u64(0).u64(0);
        }
        args.ptr(a_log, stream)
            .ptr(dt_bias, stream)
            .ptr(&z_in, stream)
            .ptr(norm_w, stream)
            .ptr_mut(state, stream)
            .ptr_mut(&mut core_out, stream)
            .ptr_mut(&mut normed_out, stream)
            .ptr_mut(&mut qk_done, stream)
            .ptr_mut(&mut head_done, stream)
            .i32(i32::try_from(key_heads)?)
            .i32(i32::try_from(value_heads)?)
            .f32(eps)
            .i32(i32::from(use_sigmoid));
        let func = if is_bf16 {
            &self.gdn_fused_step_bf16
        } else {
            &self.gdn_fused_step_fp16
        };
        // SAFETY: buffers validated by caller; only read-only weights (`conv_w`, `a_log`, `dt_bias`,
        // `norm_w`) are loaded before `pdl_wait()`.
        unsafe {
            args.launch_pdl(stream, func, cfg)?;
        }
        Ok(())
    }

    /// 3-stage Chunk-64 Tensor Core GDN prefill (`rows >= 64`) reading/writing FP16 or BF16 state.
    ///
    /// # Errors
    ///
    /// Returns an error if dimensions overflow or any CUDA launch fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the Chunk-64 GDN prefill CUDA kernel signature"
    )]
    pub fn gdn_prefill_chunk64_u16(
        &self,
        stream: &Arc<CudaStream>,
        conv_qkv: &impl DeviceIn<bf16>,
        b_in: &impl DeviceIn<bf16>,
        a_in: &impl DeviceIn<bf16>,
        a_log: &CudaSlice<f32>,
        dt_bias: &CudaSlice<f32>,
        state: &mut CudaSlice<u16>,
        core_out: &mut impl DeviceOut<bf16>,
        scratch: &mut GdnChunkScratch,
        rows: usize,
        key_heads: usize,
        value_heads: usize,
        is_bf16: bool,
    ) -> anyhow::Result<()> {
        if rows < 64
            || rows > scratch.max_rows
            || key_heads != scratch.key_heads
            || value_heads != scratch.value_heads
        {
            return self.gdn_recurrence_u16(
                stream,
                conv_qkv,
                b_in,
                a_in,
                a_log,
                dt_bias,
                state,
                core_out,
                rows,
                key_heads,
                value_heads,
                is_bf16,
            );
        }
        let conv_qkv = conv_qkv.view();
        let b_in = b_in.view();
        let a_in = a_in.view();
        let mut core_out = core_out.view_mut();
        let rows_i = i32::try_from(rows)?;
        let key_heads_i = i32::try_from(key_heads)?;
        let value_heads_i = i32::try_from(value_heads)?;
        let num_chunks = u32::try_from(rows.div_ceil(64))?;
        let vh_u32 = u32::try_from(value_heads)?;
        let state_fn = if is_bf16 {
            &self.gdn_chunk64_state_bf16
        } else {
            &self.gdn_chunk64_state_fp16
        };
        // SAFETY: scratch buffers are sized for `max_rows >= rows` and exact `key_heads`/`value_heads`.
        unsafe {
            stream
                .launch_builder(&self.gdn_chunk64_wy)
                .arg(&conv_qkv)
                .arg(&b_in)
                .arg(&a_in)
                .arg(a_log)
                .arg(dt_bias)
                .arg(&mut scratch.q_norm)
                .arg(&mut scratch.k_norm)
                .arg(&mut scratch.w)
                .arg(&mut scratch.u)
                .arg(&mut scratch.gamma)
                .arg(&mut scratch.exp_g)
                .arg(&mut scratch.exp_tail)
                .arg(&rows_i)
                .arg(&key_heads_i)
                .arg(&value_heads_i)
                .launch(LaunchConfig {
                    grid_dim: (num_chunks, vh_u32, 1),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: 50_176,
                })?;
            stream
                .launch_builder(state_fn)
                .arg(&scratch.q_norm)
                .arg(&scratch.k_norm)
                .arg(&scratch.w)
                .arg(&mut scratch.u)
                .arg(&mut scratch.qs)
                .arg(&scratch.exp_g)
                .arg(&scratch.exp_tail)
                .arg(state)
                .arg(&rows_i)
                .arg(&key_heads_i)
                .arg(&value_heads_i)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(value_heads * 4)?, 1, 1),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
            stream
                .launch_builder(&self.gdn_chunk64_out)
                .arg(&scratch.q_norm)
                .arg(&scratch.k_norm)
                .arg(&scratch.u)
                .arg(&scratch.qs)
                .arg(&scratch.gamma)
                .arg(&mut core_out)
                .arg(&rows_i)
                .arg(&key_heads_i)
                .arg(&value_heads_i)
                .launch(LaunchConfig {
                    grid_dim: (num_chunks, vh_u32, 1),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Read-only verify variant of GDN recurrence for FP16/BF16 recurrent state.
    ///
    /// # Errors
    ///
    /// Returns an error if dimensions overflow or the CUDA launch fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the GDN verify-record CUDA kernel signature"
    )]
    pub fn gdn_recurrence_verify_record_u16(
        &self,
        stream: &Arc<CudaStream>,
        conv_qkv: &impl DeviceIn<bf16>,
        b_in: &impl DeviceIn<bf16>,
        a_in: &impl DeviceIn<bf16>,
        a_log: &CudaSlice<f32>,
        dt_bias: &CudaSlice<f32>,
        state_in: &CudaSlice<u16>,
        rec_k: &mut CudaSlice<f32>,
        rec_v: &mut CudaSlice<f32>,
        rec_db: &mut CudaSlice<f32>,
        core_out: &mut impl DeviceOut<bf16>,
        branch_parent_ptr: Option<&CudaSlice<i32>>,
        rows: usize,
        key_heads: usize,
        value_heads: usize,
        is_bf16: bool,
    ) -> anyhow::Result<()> {
        ensure!(
            rows <= 32,
            "gdn_recurrence_verify_record_u16 requires rows <= 32, got {rows}"
        );
        let conv_qkv = conv_qkv.view();
        let b_in = b_in.view();
        let a_in = a_in.view();
        let mut core_out = core_out.view_mut();
        let rows_i = i32::try_from(rows)?;
        let key_heads_i = i32::try_from(key_heads)?;
        let value_heads_i = i32::try_from(value_heads)?;
        let func = if is_bf16 {
            &self.gdn_recurrence_verify_record_bf16
        } else {
            &self.gdn_recurrence_verify_record_fp16
        };
        let mut args = KernelArgs::default();
        args.ptr(&conv_qkv, stream)
            .ptr(&b_in, stream)
            .ptr(&a_in, stream)
            .ptr(a_log, stream)
            .ptr(dt_bias, stream)
            .ptr(state_in, stream)
            .ptr_mut(rec_k, stream)
            .ptr_mut(rec_v, stream)
            .ptr_mut(rec_db, stream)
            .ptr_mut(&mut core_out, stream);
        if let Some(bp) = branch_parent_ptr {
            args.ptr(bp, stream);
        } else {
            args.u64(0u64);
        }
        args.i32(rows_i).i32(key_heads_i).i32(value_heads_i);
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(value_heads * 4)?, 1, 1),
            block_dim: (BLOCK_128, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: `state_in` is `[value_heads, 128, 128]` U16 and record buffers are sized for `rows`;
        // only read-only `(a_log, dt_bias)` are preloaded before `pdl_wait()`.
        unsafe {
            args.launch_pdl(stream, func, cfg)?;
        }
        Ok(())
    }

    /// Batched post-verify GDN state commit across all GDN layers for FP16/BF16 state.
    ///
    /// # Errors
    ///
    /// Returns an error if dimensions overflow or the CUDA launch fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the batched GDN commit CUDA kernel signature"
    )]
    pub fn gdn_commit_replay_batch_u16(
        &self,
        stream: &Arc<CudaStream>,
        layer_ptrs: &CudaSlice<u64>,
        num_layers: usize,
        slot: usize,
        conv_elems: usize,
        keep: usize,
        leaf_row: Option<usize>,
        key_heads: usize,
        value_heads: usize,
        is_bf16: bool,
    ) -> anyhow::Result<()> {
        self.gdn_commit_replay_batch_u16_slot(
            stream,
            layer_ptrs,
            num_layers,
            slot,
            conv_elems,
            keep,
            leaf_row,
            key_heads,
            value_heads,
            is_bf16,
            None,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the batched GDN commit CUDA kernel signature with optional device slot"
    )]
    pub fn gdn_commit_replay_batch_u16_slot(
        &self,
        stream: &Arc<CudaStream>,
        layer_ptrs: &CudaSlice<u64>,
        num_layers: usize,
        slot: usize,
        conv_elems: usize,
        keep: usize,
        leaf_row: Option<usize>,
        key_heads: usize,
        value_heads: usize,
        is_bf16: bool,
        slot_ptr: Option<&CudaSlice<i32>>,
    ) -> anyhow::Result<()> {
        if num_layers == 0 {
            return Ok(());
        }
        ensure!(layer_ptrs.len() >= num_layers * 6);
        let num_layers_i = i32::try_from(num_layers)?;
        let slot_i = i32::try_from(slot)?;
        let conv_i = i32::try_from(conv_elems)?;
        let keep_i = i32::try_from(keep)?;
        let leaf_i = match leaf_row {
            Some(r) => i32::try_from(r)?,
            None => -1,
        };
        let key_heads_i = i32::try_from(key_heads)?;
        let value_heads_i = i32::try_from(value_heads)?;
        let slot_dev_ptr = slot_ptr.map_or(0u64, |p| p.device_ptr(stream).0);
        let grid_y = if slot_ptr.is_some() {
            1u32
        } else {
            u32::try_from(num_layers)?
        };
        let func = if is_bf16 {
            &self.gdn_commit_replay_batch_bf16
        } else {
            &self.gdn_commit_replay_batch_fp16
        };
        // SAFETY: `layer_ptrs` device addresses validated when constructed from live layer states.
        unsafe {
            stream
                .launch_builder(func)
                .arg(layer_ptrs)
                .arg(&num_layers_i)
                .arg(&slot_i)
                .arg(&conv_i)
                .arg(&keep_i)
                .arg(&leaf_i)
                .arg(&key_heads_i)
                .arg(&value_heads_i)
                .arg(&slot_dev_ptr)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(value_heads * 4)?, grid_y, 1),
                    block_dim: (BLOCK_128, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Multi-slot batched GDN recurrence (`B = 2..=16`) with vectorized `uint2` `.cs` FP16/BF16
    /// state loads & stores.
    ///
    /// # Errors
    ///
    /// Returns an error if dimensions overflow or the CUDA launch fails.
    #[expect(
        clippy::similar_names,
        clippy::too_many_arguments,
        reason = "mirrors the batched GDN recurrence CUDA kernel signature"
    )]
    pub fn gdn_recurrence_batch_u16(
        &self,
        stream: &Arc<CudaStream>,
        conv_qkv: &impl DeviceIn<bf16>,
        b_in: &impl DeviceIn<bf16>,
        a_in: &impl DeviceIn<bf16>,
        a_log: &CudaSlice<f32>,
        dt_bias: &CudaSlice<f32>,
        state_ptrs: &CudaSlice<u64>,
        slot_ids: &CudaSlice<i32>,
        core_out: &mut impl DeviceOut<bf16>,
        batch: usize,
        num_k_heads: usize,
        num_v_heads: usize,
        is_bf16: bool,
    ) -> anyhow::Result<()> {
        let conv_qkv = conv_qkv.view();
        let b_in = b_in.view();
        let a_in = a_in.view();
        let mut core_out = core_out.view_mut();
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(num_v_heads * 2)?, u32::try_from(batch)?, 1),
            block_dim: (BLOCK_128, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = KernelArgs::default();
        args.ptr(&conv_qkv, stream)
            .ptr(&b_in, stream)
            .ptr(&a_in, stream)
            .ptr(a_log, stream)
            .ptr(dt_bias, stream)
            .ptr(state_ptrs, stream)
            .ptr(slot_ids, stream)
            .ptr_mut(&mut core_out, stream)
            .i32(i32::try_from(batch)?)
            .i32(i32::try_from(num_k_heads)?)
            .i32(i32::try_from(num_v_heads)?);
        let func = if is_bf16 {
            &self.gdn_recurrence_batch_bf16
        } else {
            &self.gdn_recurrence_batch_fp16
        };
        // SAFETY: per-slot states sized `[num_v_heads, 128, 128]` U16; only read-only `a_log`/`dt_bias`
        // are preloaded before `pdl_wait()`.
        unsafe {
            args.launch_pdl(stream, func, cfg)?;
        }
        Ok(())
    }

    /// Single-stream / short-chunk GDN recurrence with dynamic per-v-col E4M3 FP8 state storage.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the FP8 GDN recurrence CUDA kernel signature"
    )]
    pub fn gdn_recurrence_fp8(
        &self,
        stream: &Arc<CudaStream>,
        conv_qkv: &impl DeviceIn<bf16>,
        b_in: &impl DeviceIn<bf16>,
        a_in: &impl DeviceIn<bf16>,
        a_log: &CudaSlice<f32>,
        dt_bias: &CudaSlice<f32>,
        state: &mut CudaSlice<u8>,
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
        let mut args = KernelArgs::default();
        args.ptr(&conv_qkv, stream)
            .ptr(&b_in, stream)
            .ptr(&a_in, stream)
            .ptr(a_log, stream)
            .ptr(dt_bias, stream)
            .ptr_mut(state, stream)
            .ptr_mut(&mut core_out, stream)
            .i32(i32::try_from(rows)?)
            .i32(i32::try_from(key_heads)?)
            .i32(i32::try_from(value_heads)?);
        // SAFETY: `state` holds `value_heads * 16_896` bytes; only read-only `a_log`/`dt_bias` preloaded before `pdl_wait()`.
        unsafe {
            args.launch_pdl(stream, &self.gdn_recurrence_fp8, cfg)?;
        }
        Ok(())
    }

    /// 3-in-1 single-token decode GDN step with dynamic per-v-col E4M3 FP8 state storage.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the fused 3-in-1 FP8 GDN decode CUDA kernel signature"
    )]
    pub fn gdn_fused_step_fp8(
        &self,
        stream: &Arc<CudaStream>,
        raw_qkv: &impl DeviceIn<bf16>,
        conv_w: &CudaSlice<bf16>,
        conv_state: &mut CudaSlice<bf16>,
        b_in: &impl DeviceIn<bf16>,
        a_in: &impl DeviceIn<bf16>,
        fused_ba: Option<(&impl DeviceIn<bf16>, &CudaSlice<bf16>, &CudaSlice<bf16>)>,
        a_log: &CudaSlice<f32>,
        dt_bias: &CudaSlice<f32>,
        z_in: &impl DeviceIn<bf16>,
        norm_w: &CudaSlice<bf16>,
        state: &mut CudaSlice<u8>,
        core_out: &mut impl DeviceOut<bf16>,
        normed_out: &mut impl DeviceOut<bf16>,
        qk_done: &mut impl DeviceOut<u32>,
        head_done: &mut impl DeviceOut<u32>,
        key_heads: usize,
        value_heads: usize,
        eps: f32,
        use_sigmoid: bool,
    ) -> anyhow::Result<()> {
        let raw_qkv = raw_qkv.view();
        let b_in = b_in.view();
        let a_in = a_in.view();
        let z_in = z_in.view();
        let mut core_out = core_out.view_mut();
        let mut normed_out = normed_out.view_mut();
        let mut qk_done = qk_done.view_mut();
        let mut head_done = head_done.view_mut();
        let x_mixed_view = fused_ba.map(|(x, _, _)| x.view());
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(value_heads * 4)?, 1, 1),
            block_dim: (BLOCK_128, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = KernelArgs::default();
        args.ptr(&raw_qkv, stream)
            .ptr(conv_w, stream)
            .ptr_mut(conv_state, stream)
            .ptr(&b_in, stream)
            .ptr(&a_in, stream);
        if let (Some(xm), Some((_, wb, wa))) = (&x_mixed_view, fused_ba) {
            args.ptr(xm, stream).ptr(wb, stream).ptr(wa, stream);
        } else {
            args.u64(0).u64(0).u64(0);
        }
        args.ptr(a_log, stream)
            .ptr(dt_bias, stream)
            .ptr(&z_in, stream)
            .ptr(norm_w, stream)
            .ptr_mut(state, stream)
            .ptr_mut(&mut core_out, stream)
            .ptr_mut(&mut normed_out, stream)
            .ptr_mut(&mut qk_done, stream)
            .ptr_mut(&mut head_done, stream)
            .i32(i32::try_from(key_heads)?)
            .i32(i32::try_from(value_heads)?)
            .f32(eps)
            .i32(i32::from(use_sigmoid));
        // SAFETY: buffers validated by caller; preloaded buffers are read-only or previous-step state.
        unsafe {
            args.launch_pdl(stream, &self.laminar.qwen4_gdn_fused_step_fp8, cfg)?;
        }
        Ok(())
    }

    /// 3-stage Chunk-64 Tensor Core GDN prefill (`rows >= 64`) reading/writing dynamic FP8 state.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the Chunk-64 FP8 GDN prefill CUDA kernel signature"
    )]
    pub fn gdn_prefill_chunk64_fp8(
        &self,
        stream: &Arc<CudaStream>,
        conv_qkv: &impl DeviceIn<bf16>,
        b_in: &impl DeviceIn<bf16>,
        a_in: &impl DeviceIn<bf16>,
        a_log: &CudaSlice<f32>,
        dt_bias: &CudaSlice<f32>,
        state: &mut CudaSlice<u8>,
        core_out: &mut impl DeviceOut<bf16>,
        scratch: &mut GdnChunkScratch,
        rows: usize,
        key_heads: usize,
        value_heads: usize,
    ) -> anyhow::Result<()> {
        if rows < 64
            || rows > scratch.max_rows
            || key_heads != scratch.key_heads
            || value_heads != scratch.value_heads
        {
            return self.gdn_recurrence_fp8(
                stream,
                conv_qkv,
                b_in,
                a_in,
                a_log,
                dt_bias,
                state,
                core_out,
                rows,
                key_heads,
                value_heads,
            );
        }
        let conv_qkv = conv_qkv.view();
        let b_in = b_in.view();
        let a_in = a_in.view();
        let mut core_out = core_out.view_mut();
        let rows_i = i32::try_from(rows)?;
        let key_heads_i = i32::try_from(key_heads)?;
        let value_heads_i = i32::try_from(value_heads)?;
        let num_chunks = u32::try_from(rows.div_ceil(64))?;
        let vh_u32 = u32::try_from(value_heads)?;
        // SAFETY: scratch buffers are sized for `max_rows >= rows` and `state` holds `value_heads * 16_896` bytes.
        unsafe {
            stream
                .launch_builder(&self.gdn_chunk64_wy)
                .arg(&conv_qkv)
                .arg(&b_in)
                .arg(&a_in)
                .arg(a_log)
                .arg(dt_bias)
                .arg(&mut scratch.q_norm)
                .arg(&mut scratch.k_norm)
                .arg(&mut scratch.w)
                .arg(&mut scratch.u)
                .arg(&mut scratch.gamma)
                .arg(&mut scratch.exp_g)
                .arg(&mut scratch.exp_tail)
                .arg(&rows_i)
                .arg(&key_heads_i)
                .arg(&value_heads_i)
                .launch(LaunchConfig {
                    grid_dim: (num_chunks, vh_u32, 1),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: 50_176,
                })?;
            stream
                .launch_builder(&self.gdn_chunk64_state_fp8)
                .arg(&scratch.q_norm)
                .arg(&scratch.k_norm)
                .arg(&scratch.w)
                .arg(&mut scratch.u)
                .arg(&mut scratch.qs)
                .arg(&scratch.exp_g)
                .arg(&scratch.exp_tail)
                .arg(state)
                .arg(&rows_i)
                .arg(&key_heads_i)
                .arg(&value_heads_i)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(value_heads * 4)?, 1, 1),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
            stream
                .launch_builder(&self.gdn_chunk64_out)
                .arg(&scratch.q_norm)
                .arg(&scratch.k_norm)
                .arg(&scratch.u)
                .arg(&scratch.qs)
                .arg(&scratch.gamma)
                .arg(&mut core_out)
                .arg(&rows_i)
                .arg(&key_heads_i)
                .arg(&value_heads_i)
                .launch(LaunchConfig {
                    grid_dim: (num_chunks, vh_u32, 1),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Read-only verify variant of GDN recurrence for dynamic per-v-col E4M3 FP8 state.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the FP8 GDN verify-record CUDA kernel signature"
    )]
    pub fn gdn_recurrence_verify_record_fp8(
        &self,
        stream: &Arc<CudaStream>,
        conv_qkv: &impl DeviceIn<bf16>,
        b_in: &impl DeviceIn<bf16>,
        a_in: &impl DeviceIn<bf16>,
        a_log: &CudaSlice<f32>,
        dt_bias: &CudaSlice<f32>,
        state_in: &CudaSlice<u8>,
        rec_k: &mut CudaSlice<f32>,
        rec_v: &mut CudaSlice<f32>,
        rec_db: &mut CudaSlice<f32>,
        core_out: &mut impl DeviceOut<bf16>,
        branch_parent_ptr: Option<&CudaSlice<i32>>,
        rows: usize,
        key_heads: usize,
        value_heads: usize,
    ) -> anyhow::Result<()> {
        ensure!(
            rows <= 32,
            "gdn_recurrence_verify_record_fp8 requires rows <= 32, got {rows}"
        );
        let conv_qkv = conv_qkv.view();
        let b_in = b_in.view();
        let a_in = a_in.view();
        let mut core_out = core_out.view_mut();
        let rows_i = i32::try_from(rows)?;
        let key_heads_i = i32::try_from(key_heads)?;
        let value_heads_i = i32::try_from(value_heads)?;
        let mut args = KernelArgs::default();
        args.ptr(&conv_qkv, stream)
            .ptr(&b_in, stream)
            .ptr(&a_in, stream)
            .ptr(a_log, stream)
            .ptr(dt_bias, stream)
            .ptr(state_in, stream)
            .ptr_mut(rec_k, stream)
            .ptr_mut(rec_v, stream)
            .ptr_mut(rec_db, stream)
            .ptr_mut(&mut core_out, stream);
        if let Some(bp) = branch_parent_ptr {
            args.ptr(bp, stream);
        } else {
            args.u64(0u64);
        }
        args.i32(rows_i).i32(key_heads_i).i32(value_heads_i);
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(value_heads * 4)?, 1, 1),
            block_dim: (BLOCK_128, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: `state_in` holds `value_heads * 16_896` bytes and record buffers are sized for `rows`.
        unsafe {
            args.launch_pdl(
                stream,
                &self.laminar.qwen4_gdn_recurrence_verify_record_fp8,
                cfg,
            )?;
        }
        Ok(())
    }

    /// Batched post-verify GDN state commit across all GDN layers for dynamic FP8 state.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the batched FP8 GDN commit CUDA kernel signature"
    )]
    pub fn gdn_commit_replay_batch_fp8(
        &self,
        stream: &Arc<CudaStream>,
        layer_ptrs: &CudaSlice<u64>,
        num_layers: usize,
        slot: usize,
        conv_elems: usize,
        keep: usize,
        leaf_row: Option<usize>,
        key_heads: usize,
        value_heads: usize,
    ) -> anyhow::Result<()> {
        self.gdn_commit_replay_batch_fp8_slot(
            stream,
            layer_ptrs,
            num_layers,
            slot,
            conv_elems,
            keep,
            leaf_row,
            key_heads,
            value_heads,
            None,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the batched FP8 GDN commit CUDA kernel signature with optional device slot"
    )]
    pub fn gdn_commit_replay_batch_fp8_slot(
        &self,
        stream: &Arc<CudaStream>,
        layer_ptrs: &CudaSlice<u64>,
        num_layers: usize,
        slot: usize,
        conv_elems: usize,
        keep: usize,
        leaf_row: Option<usize>,
        key_heads: usize,
        value_heads: usize,
        slot_ptr: Option<&CudaSlice<i32>>,
    ) -> anyhow::Result<()> {
        if num_layers == 0 {
            return Ok(());
        }
        ensure!(layer_ptrs.len() >= num_layers * 6);
        let num_layers_i = i32::try_from(num_layers)?;
        let slot_i = i32::try_from(slot)?;
        let conv_i = i32::try_from(conv_elems)?;
        let keep_i = i32::try_from(keep)?;
        let leaf_i = match leaf_row {
            Some(r) => i32::try_from(r)?,
            None => -1,
        };
        let key_heads_i = i32::try_from(key_heads)?;
        let value_heads_i = i32::try_from(value_heads)?;
        let slot_dev_ptr = slot_ptr.map_or(0u64, |p| p.device_ptr(stream).0);
        let grid_y = if slot_ptr.is_some() {
            1u32
        } else {
            u32::try_from(num_layers)?
        };
        // SAFETY: `layer_ptrs` device addresses validated when constructed from live layer states.
        unsafe {
            stream
                .launch_builder(&self.gdn_commit_replay_batch_fp8)
                .arg(layer_ptrs)
                .arg(&num_layers_i)
                .arg(&slot_i)
                .arg(&conv_i)
                .arg(&keep_i)
                .arg(&leaf_i)
                .arg(&key_heads_i)
                .arg(&value_heads_i)
                .arg(&slot_dev_ptr)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(value_heads * 4)?, grid_y, 1),
                    block_dim: (BLOCK_128, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Multi-slot batched GDN recurrence (`B = 2..=128`) with dynamic per-v-col E4M3 FP8 state
    /// (`uint32_t` `.cs` loads/stores = 2x less DRAM traffic than FP16).
    #[expect(
        clippy::similar_names,
        clippy::too_many_arguments,
        reason = "mirrors the batched FP8 GDN recurrence CUDA kernel signature"
    )]
    pub fn gdn_recurrence_batch_fp8(
        &self,
        stream: &Arc<CudaStream>,
        conv_qkv: &impl DeviceIn<bf16>,
        b_in: &impl DeviceIn<bf16>,
        a_in: &impl DeviceIn<bf16>,
        a_log: &CudaSlice<f32>,
        dt_bias: &CudaSlice<f32>,
        state_ptrs: &CudaSlice<u64>,
        slot_ids: &CudaSlice<i32>,
        core_out: &mut impl DeviceOut<bf16>,
        batch: usize,
        num_k_heads: usize,
        num_v_heads: usize,
    ) -> anyhow::Result<()> {
        let conv_qkv = conv_qkv.view();
        let b_in = b_in.view();
        let a_in = a_in.view();
        let mut core_out = core_out.view_mut();
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(num_v_heads * 2)?, u32::try_from(batch)?, 1),
            block_dim: (BLOCK_128, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = KernelArgs::default();
        args.ptr(&conv_qkv, stream)
            .ptr(&b_in, stream)
            .ptr(&a_in, stream)
            .ptr(a_log, stream)
            .ptr(dt_bias, stream)
            .ptr(state_ptrs, stream)
            .ptr(slot_ids, stream)
            .ptr_mut(&mut core_out, stream)
            .i32(i32::try_from(batch)?)
            .i32(i32::try_from(num_k_heads)?)
            .i32(i32::try_from(num_v_heads)?);
        // SAFETY: per-slot states sized `num_v_heads * 16_896` bytes; only read-only metadata preloaded.
        unsafe {
            args.launch_pdl(stream, &self.laminar.qwen4_gdn_recurrence_batch_fp8, cfg)?;
        }
        Ok(())
    }

    /// Read-only batched verify PLE gather (FP8) for `batch` streams x `w` sequential rows.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the batched verify PLE gather CUDA kernel signature"
    )]
    pub fn ple_gather_fp8_batch_verify(
        &self,
        stream: &Arc<CudaStream>,
        ple_table: &CudaSlice<u8>,
        ple_weight_scale: f32,
        token_ids: &impl DeviceIn<u32>,
        hist_ptrs: &CudaSlice<u64>,
        slot_ids: &CudaSlice<i32>,
        multipliers: &CudaSlice<i64>,
        head_vocab_sizes: &CudaSlice<i64>,
        head_offsets: &CudaSlice<i64>,
        out: &mut impl DeviceOut<bf16>,
        batch: usize,
        w: usize,
        heads_per_ngram: usize,
        ple_head_dim: usize,
        eos_id: i64,
    ) -> anyhow::Result<()> {
        let token_ids = token_ids.view();
        let mut out = out.view_mut();
        let batch_i = i32::try_from(batch)?;
        let w_i = i32::try_from(w)?;
        let hpn_i = i32::try_from(heads_per_ngram)?;
        let phd_i = i32::try_from(ple_head_dim)?;
        let ngram_heads = 2 * heads_per_ngram;
        // SAFETY: buffer dimensions validated by caller.
        unsafe {
            stream
                .launch_builder(&self.ple_gather_fp8_batch_verify)
                .arg(ple_table)
                .arg(&ple_weight_scale)
                .arg(&token_ids)
                .arg(hist_ptrs)
                .arg(slot_ids)
                .arg(multipliers)
                .arg(head_vocab_sizes)
                .arg(head_offsets)
                .arg(&mut out)
                .arg(&batch_i)
                .arg(&w_i)
                .arg(&hpn_i)
                .arg(&phd_i)
                .arg(&eos_id)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(batch * w)?, u32::try_from(ngram_heads)?, 1),
                    block_dim: (u32::try_from(ple_head_dim)?, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Read-only batched verify PLE gather (BF16) for `batch` streams x `w` sequential rows.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the batched verify PLE gather CUDA kernel signature"
    )]
    pub fn ple_gather_bf16_batch_verify(
        &self,
        stream: &Arc<CudaStream>,
        ple_table: &CudaSlice<bf16>,
        token_ids: &impl DeviceIn<u32>,
        hist_ptrs: &CudaSlice<u64>,
        slot_ids: &CudaSlice<i32>,
        multipliers: &CudaSlice<i64>,
        head_vocab_sizes: &CudaSlice<i64>,
        head_offsets: &CudaSlice<i64>,
        out: &mut impl DeviceOut<bf16>,
        batch: usize,
        w: usize,
        heads_per_ngram: usize,
        ple_head_dim: usize,
        eos_id: i64,
    ) -> anyhow::Result<()> {
        let token_ids = token_ids.view();
        let mut out = out.view_mut();
        let batch_i = i32::try_from(batch)?;
        let w_i = i32::try_from(w)?;
        let hpn_i = i32::try_from(heads_per_ngram)?;
        let phd_i = i32::try_from(ple_head_dim)?;
        let ngram_heads = 2 * heads_per_ngram;
        // SAFETY: buffer dimensions validated by caller.
        unsafe {
            stream
                .launch_builder(&self.ple_gather_bf16_batch_verify)
                .arg(ple_table)
                .arg(&token_ids)
                .arg(hist_ptrs)
                .arg(slot_ids)
                .arg(multipliers)
                .arg(head_vocab_sizes)
                .arg(head_offsets)
                .arg(&mut out)
                .arg(&batch_i)
                .arg(&w_i)
                .arg(&hpn_i)
                .arg(&phd_i)
                .arg(&eos_id)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(batch * w)?, u32::try_from(ngram_heads)?, 1),
                    block_dim: (u32::try_from(ple_head_dim)?, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Read-only batched verify PLE dilated conv1d + SiLU + residual add (`batch` streams x `w` rows).
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the batched verify PLE dilated conv CUDA kernel signature"
    )]
    pub fn ple_dilated_conv_add_batch_verify(
        &self,
        stream: &Arc<CudaStream>,
        hidden_states: &mut impl DeviceOut<bf16>,
        gated_value: &impl DeviceIn<bf16>,
        x_normed: &impl DeviceIn<bf16>,
        weight: &CudaSlice<bf16>,
        conv_ptrs: &CudaSlice<u64>,
        slot_ids: &CudaSlice<i32>,
        x_hist: &mut CudaSlice<bf16>,
        batch: usize,
        w: usize,
        channels: usize,
    ) -> anyhow::Result<()> {
        let mut hidden_states = hidden_states.view_mut();
        let gated_value = gated_value.view();
        let x_normed = x_normed.view();
        let batch_i = i32::try_from(batch)?;
        let w_i = i32::try_from(w)?;
        let ch_i = i32::try_from(channels)?;
        // SAFETY: buffer dimensions validated by caller.
        unsafe {
            stream
                .launch_builder(&self.ple_dilated_conv_add_batch_verify)
                .arg(&mut hidden_states)
                .arg(&gated_value)
                .arg(&x_normed)
                .arg(weight)
                .arg(conv_ptrs)
                .arg(slot_ids)
                .arg(x_hist)
                .arg(&batch_i)
                .arg(&w_i)
                .arg(&ch_i)
                .launch(LaunchConfig {
                    grid_dim: (
                        u32::try_from(batch)?,
                        u32::try_from(channels.div_ceil(256))?,
                        1,
                    ),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Post-verify commit of PLE `conv_state` and `token_hist` with per-stream `keep_per_stream`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the batched PLE commit CUDA kernel signature"
    )]
    pub fn ple_commit_batch(
        &self,
        stream: &Arc<CudaStream>,
        x_hist: &CudaSlice<bf16>,
        token_ids: &impl DeviceIn<u32>,
        conv_ptrs: &CudaSlice<u64>,
        hist_ptrs: &CudaSlice<u64>,
        slot_ids: &CudaSlice<i32>,
        keep_per_stream: &CudaSlice<i32>,
        batch: usize,
        w: usize,
        channels: usize,
    ) -> anyhow::Result<()> {
        let token_ids = token_ids.view();
        let batch_i = i32::try_from(batch)?;
        let w_i = i32::try_from(w)?;
        let ch_i = i32::try_from(channels)?;
        // SAFETY: buffer dimensions validated by caller.
        unsafe {
            stream
                .launch_builder(&self.ple_commit_batch)
                .arg(x_hist)
                .arg(&token_ids)
                .arg(conv_ptrs)
                .arg(hist_ptrs)
                .arg(slot_ids)
                .arg(keep_per_stream)
                .arg(&batch_i)
                .arg(&w_i)
                .arg(&ch_i)
                .launch(LaunchConfig {
                    grid_dim: (
                        u32::try_from(batch)?,
                        u32::try_from(channels.div_ceil(256))?,
                        1,
                    ),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Read-only batched verify GDN conv1d + SiLU (`batch` streams x `w` rows); saves raw `x` into `raw_qkv_hist`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the batched verify GDN conv1d CUDA kernel signature"
    )]
    pub fn gdn_conv1d_silu_batch_verify(
        &self,
        stream: &Arc<CudaStream>,
        x: &impl DeviceIn<bf16>,
        weight: &CudaSlice<bf16>,
        conv_ptrs: &CudaSlice<u64>,
        slot_ids: &CudaSlice<i32>,
        raw_qkv_hist: &mut CudaSlice<bf16>,
        out: &mut impl DeviceOut<bf16>,
        batch: usize,
        w: usize,
        channels: usize,
    ) -> anyhow::Result<()> {
        let x = x.view();
        let mut out = out.view_mut();
        let (grid_x, block_x) = if channels.is_multiple_of(8) {
            (u32::try_from((channels / 8).div_ceil(128))?, BLOCK_128)
        } else {
            (u32::try_from(channels.div_ceil(256))?, BLOCK_256)
        };
        let cfg = LaunchConfig {
            grid_dim: (grid_x, u32::try_from(batch)?, 1),
            block_dim: (block_x, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = KernelArgs::default();
        args.ptr(&x, stream)
            .ptr(weight, stream)
            .ptr(conv_ptrs, stream)
            .ptr(slot_ids, stream)
            .ptr_mut(raw_qkv_hist, stream)
            .ptr_mut(&mut out, stream)
            .i32(i32::try_from(batch)?)
            .i32(i32::try_from(w)?)
            .i32(i32::try_from(channels)?);
        // SAFETY: buffers validated by caller; only read-only weights preloaded before `pdl_wait()`.
        unsafe {
            args.launch_pdl(stream, &self.gdn_conv1d_silu_batch_verify, cfg)?;
        }
        Ok(())
    }

    /// Read-only batched verify GDN recurrence (`batch` streams x `w` rows) recording `rec_k/v/db`.
    /// `state_fmt`: 0 = F32, 1 = FP16, 2 = BF16, 3 = FP8.
    #[expect(
        clippy::similar_names,
        clippy::too_many_arguments,
        reason = "mirrors the batched verify GDN recurrence CUDA kernel signature"
    )]
    pub fn gdn_recurrence_verify_record_batch(
        &self,
        stream: &Arc<CudaStream>,
        conv_qkv: &impl DeviceIn<bf16>,
        b_in: &impl DeviceIn<bf16>,
        a_in: &impl DeviceIn<bf16>,
        a_log: &CudaSlice<f32>,
        dt_bias: &CudaSlice<f32>,
        state_ptrs: &CudaSlice<u64>,
        slot_ids: &CudaSlice<i32>,
        rec_k: &mut CudaSlice<f32>,
        rec_v: &mut CudaSlice<f32>,
        rec_db: &mut CudaSlice<f32>,
        core_out: &mut impl DeviceOut<bf16>,
        batch: usize,
        w: usize,
        num_k_heads: usize,
        num_v_heads: usize,
        state_fmt: u8,
    ) -> anyhow::Result<()> {
        let conv_qkv = conv_qkv.view();
        let b_in = b_in.view();
        let a_in = a_in.view();
        let mut core_out = core_out.view_mut();
        let func = match state_fmt {
            0 => &self.gdn_recurrence_verify_record_batch_f32,
            1 => &self.gdn_recurrence_verify_record_batch_fp16,
            2 => &self.gdn_recurrence_verify_record_batch_bf16,
            3 => &self.gdn_recurrence_verify_record_batch_fp8,
            other => anyhow::bail!("unsupported GDN state_fmt {other}"),
        };
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(num_v_heads * 2)?, u32::try_from(batch)?, 1),
            block_dim: (BLOCK_128, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = KernelArgs::default();
        args.ptr(&conv_qkv, stream)
            .ptr(&b_in, stream)
            .ptr(&a_in, stream)
            .ptr(a_log, stream)
            .ptr(dt_bias, stream)
            .ptr(state_ptrs, stream)
            .ptr(slot_ids, stream)
            .ptr_mut(rec_k, stream)
            .ptr_mut(rec_v, stream)
            .ptr_mut(rec_db, stream)
            .ptr_mut(&mut core_out, stream)
            .i32(i32::try_from(batch)?)
            .i32(i32::try_from(w)?)
            .i32(i32::try_from(num_k_heads)?)
            .i32(i32::try_from(num_v_heads)?);
        // SAFETY: per-slot states and record buffers validated by caller.
        unsafe {
            args.launch_pdl(stream, func, cfg)?;
        }
        Ok(())
    }

    /// Single-launch post-verify multi-slot GDN commit across all GDN layers and `batch` streams.
    /// `state_fmt`: 0 = F32, 1 = FP16, 2 = BF16, 3 = FP8.
    #[expect(
        clippy::similar_names,
        clippy::too_many_arguments,
        reason = "mirrors the multi-slot batched GDN commit CUDA kernel signature"
    )]
    pub fn gdn_commit_replay_multi_slot(
        &self,
        stream: &Arc<CudaStream>,
        layer_ptrs: &CudaSlice<u64>,
        num_layers: usize,
        slot_ids: &CudaSlice<i32>,
        keep_per_stream: &CudaSlice<i32>,
        batch: usize,
        w: usize,
        conv_dim: usize,
        num_k_heads: usize,
        num_v_heads: usize,
        state_fmt: u8,
    ) -> anyhow::Result<()> {
        if num_layers == 0 {
            return Ok(());
        }
        ensure!(layer_ptrs.len() >= num_layers * 6);
        let func = match state_fmt {
            0 => &self.gdn_commit_replay_multi_slot_f32,
            1 => &self.gdn_commit_replay_multi_slot_fp16,
            2 => &self.gdn_commit_replay_multi_slot_bf16,
            3 => &self.gdn_commit_replay_multi_slot_fp8,
            other => anyhow::bail!("unsupported GDN state_fmt {other}"),
        };
        let batch_i = i32::try_from(batch)?;
        let w_i = i32::try_from(w)?;
        let conv_i = i32::try_from(conv_dim)?;
        let nk_i = i32::try_from(num_k_heads)?;
        let nv_i = i32::try_from(num_v_heads)?;
        // SAFETY: `layer_ptrs` device addresses validated when constructed from live layer states.
        unsafe {
            stream
                .launch_builder(func)
                .arg(layer_ptrs)
                .arg(slot_ids)
                .arg(keep_per_stream)
                .arg(&batch_i)
                .arg(&w_i)
                .arg(&conv_i)
                .arg(&nk_i)
                .arg(&nv_i)
                .launch(LaunchConfig {
                    grid_dim: (
                        u32::try_from(num_v_heads * 2)?,
                        u32::try_from(batch)?,
                        u32::try_from(num_layers)?,
                    ),
                    block_dim: (BLOCK_128, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Read-only batched verify QSA indexer key update (`batch` streams x `w` sequential rows).
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the batched verify QSA indexer key update CUDA kernel signature"
    )]
    pub fn qsa_indexer_update_k_batch_verify(
        &self,
        stream: &Arc<CudaStream>,
        idx_qk: &impl DeviceIn<bf16>,
        k_ln_w: &CudaSlice<bf16>,
        tail_ptrs: &CudaSlice<u64>,
        k_comp_ptrs: &CudaSlice<u64>,
        slot_ids: &CudaSlice<i32>,
        base_positions: &CudaSlice<i32>,
        rope_deltas: Option<&CudaSlice<i32>>,
        idx_k_hist: &mut CudaSlice<bf16>,
        batch: usize,
        w: usize,
        eps: f32,
        rope_theta: f32,
        idx_fp8: bool,
    ) -> anyhow::Result<()> {
        let idx_qk = idx_qk.view();
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(batch)?, 1, 1),
            block_dim: (BLOCK_128, 1, 1),
            shared_mem_bytes: 0,
        };
        let rd_addr = rope_deltas.map_or(0u64, |r| r.device_ptr(stream).0);
        let func = if idx_fp8 {
            &self.qsa_indexer_update_k_batch_verify_fp8
        } else {
            &self.qsa_indexer_update_k_batch_verify
        };
        let mut args = KernelArgs::default();
        args.ptr(&idx_qk, stream)
            .ptr(k_ln_w, stream)
            .ptr(tail_ptrs, stream)
            .ptr(k_comp_ptrs, stream)
            .ptr(slot_ids, stream)
            .ptr(base_positions, stream)
            .u64(rd_addr)
            .ptr_mut(idx_k_hist, stream)
            .i32(i32::try_from(batch)?)
            .i32(i32::try_from(w)?)
            .f32(eps)
            .f32(rope_theta);
        // SAFETY: per-slot indexer buffers and `idx_k_hist` sized for `batch * w * 128`.
        unsafe {
            args.launch_pdl(stream, func, cfg)?;
        }
        Ok(())
    }

    /// Single-launch post-verify commit of QSA `idx_tail` across all QSA layers and `batch` streams.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the batched QSA indexer commit CUDA kernel signature"
    )]
    pub fn qsa_indexer_commit_batch(
        &self,
        stream: &Arc<CudaStream>,
        layer_ptrs: &CudaSlice<u64>,
        num_layers: usize,
        slot_ids: &CudaSlice<i32>,
        base_positions: &CudaSlice<i32>,
        keep_per_stream: &CudaSlice<i32>,
        batch: usize,
        w: usize,
    ) -> anyhow::Result<()> {
        if num_layers == 0 {
            return Ok(());
        }
        ensure!(layer_ptrs.len() >= num_layers * 2);
        let batch_i = i32::try_from(batch)?;
        let w_i = i32::try_from(w)?;
        // SAFETY: `layer_ptrs` device addresses validated when constructed from live layer states.
        unsafe {
            stream
                .launch_builder(&self.qsa_indexer_commit_batch)
                .arg(layer_ptrs)
                .arg(slot_ids)
                .arg(base_positions)
                .arg(keep_per_stream)
                .arg(&batch_i)
                .arg(&w_i)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(batch)?, u32::try_from(num_layers)?, 1),
                    block_dim: (BLOCK_128, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Ragged batched QSA indexer key update (variable `row_counts[b]` per stream for MTP sync).
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the ragged batched QSA indexer key update CUDA kernel signature"
    )]
    pub fn qsa_indexer_update_k_ragged_batch(
        &self,
        stream: &Arc<CudaStream>,
        idx_qk: &impl DeviceIn<bf16>,
        k_ln_w: &CudaSlice<bf16>,
        tail_ptrs: &CudaSlice<u64>,
        k_comp_ptrs: &CudaSlice<u64>,
        slot_ids: &CudaSlice<i32>,
        base_positions: &CudaSlice<i32>,
        rope_deltas: Option<&CudaSlice<i32>>,
        row_starts: &CudaSlice<i32>,
        row_counts: &CudaSlice<i32>,
        batch: usize,
        eps: f32,
        rope_theta: f32,
        idx_fp8: bool,
    ) -> anyhow::Result<()> {
        let idx_qk = idx_qk.view();
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(batch)?, 1, 1),
            block_dim: (BLOCK_128, 1, 1),
            shared_mem_bytes: 0,
        };
        let rd_addr = rope_deltas.map_or(0u64, |r| r.device_ptr(stream).0);
        let func = if idx_fp8 {
            &self.qsa_indexer_update_k_ragged_batch_fp8
        } else {
            &self.qsa_indexer_update_k_ragged_batch
        };
        let mut args = KernelArgs::default();
        args.ptr(&idx_qk, stream)
            .ptr(k_ln_w, stream)
            .ptr(tail_ptrs, stream)
            .ptr(k_comp_ptrs, stream)
            .ptr(slot_ids, stream)
            .ptr(base_positions, stream)
            .u64(rd_addr)
            .ptr(row_starts, stream)
            .ptr(row_counts, stream)
            .i32(i32::try_from(batch)?)
            .f32(eps)
            .f32(rope_theta);
        // SAFETY: per-slot indexer buffers and ragged index arrays validated by caller.
        unsafe {
            args.launch_pdl(stream, func, cfg)?;
        }
        Ok(())
    }

    /// Gathers `count` BF16 rows (`row_elems` multiple of 8): `dst[i] = src[src_rows[i]]`.
    pub fn batch_gather_rows_bf16(
        &self,
        stream: &Arc<CudaStream>,
        src: &impl DeviceIn<bf16>,
        dst: &mut impl DeviceOut<bf16>,
        src_rows: &CudaSlice<i32>,
        count: usize,
        row_elems: usize,
    ) -> anyhow::Result<()> {
        if count == 0 {
            return Ok(());
        }
        ensure!(row_elems.is_multiple_of(8));
        let src = src.view();
        let mut dst = dst.view_mut();
        let count_i = i32::try_from(count)?;
        let elems_i = i32::try_from(row_elems)?;
        let grid_y = u32::try_from((row_elems / 8).div_ceil(128))?;
        // SAFETY: caller validates row indices and buffer sizes.
        unsafe {
            stream
                .launch_builder(&self.batch_gather_rows_bf16)
                .arg(&src)
                .arg(&mut dst)
                .arg(src_rows)
                .arg(&count_i)
                .arg(&elems_i)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(count)?, grid_y, 1),
                    block_dim: (BLOCK_128, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Gathers (`to_slot = false`: `packed[i] = ptr_table[slot_ids[i]]`) or scatters
    /// (`to_slot = true`: `ptr_table[slot_ids[i]] = packed[packed_rows[i]]`) BF16 rows.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the batched slot-pointer copy CUDA kernel signature"
    )]
    pub fn batch_ptr_copy_bf16(
        &self,
        stream: &Arc<CudaStream>,
        ptr_table: &CudaSlice<u64>,
        slot_ids: &CudaSlice<i32>,
        packed: &mut impl DeviceOut<bf16>,
        packed_rows: &CudaSlice<i32>,
        count: usize,
        row_elems: usize,
        to_slot: bool,
    ) -> anyhow::Result<()> {
        if count == 0 {
            return Ok(());
        }
        ensure!(row_elems.is_multiple_of(8));
        let mut packed = packed.view_mut();
        let count_i = i32::try_from(count)?;
        let elems_i = i32::try_from(row_elems)?;
        let dir_i = i32::from(to_slot);
        let grid_y = u32::try_from((row_elems / 8).div_ceil(128))?;
        // SAFETY: caller validates pointer table addresses, slot indices, and packed buffer size.
        unsafe {
            stream
                .launch_builder(&self.batch_ptr_copy_bf16)
                .arg(ptr_table)
                .arg(slot_ids)
                .arg(&mut packed)
                .arg(packed_rows)
                .arg(&count_i)
                .arg(&elems_i)
                .arg(&dir_i)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(count)?, grid_y, 1),
                    block_dim: (BLOCK_128, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Copies `count` per-slot BF16 buffers: `dst_ptrs[s] = src_ptrs[s]` for `s = slot_ids[i]`.
    pub fn batch_ptr_pair_copy_bf16(
        &self,
        stream: &Arc<CudaStream>,
        src_ptrs: &CudaSlice<u64>,
        dst_ptrs: &CudaSlice<u64>,
        slot_ids: &CudaSlice<i32>,
        count: usize,
        row_elems: usize,
    ) -> anyhow::Result<()> {
        if count == 0 {
            return Ok(());
        }
        ensure!(row_elems.is_multiple_of(8));
        let count_i = i32::try_from(count)?;
        let elems_i = i32::try_from(row_elems)?;
        let grid_y = u32::try_from((row_elems / 8).div_ceil(128))?;
        // SAFETY: caller validates per-slot device pointers and slot indices.
        unsafe {
            stream
                .launch_builder(&self.batch_ptr_pair_copy_bf16)
                .arg(src_ptrs)
                .arg(dst_ptrs)
                .arg(slot_ids)
                .arg(&count_i)
                .arg(&elems_i)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(count)?, grid_y, 1),
                    block_dim: (BLOCK_128, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Packs `[root_tokens[i], draft_steps[0*batch + i], ..., draft_steps[(k-1)*batch + i]]`
    /// into `out_verify_tokens` on device.
    pub fn pack_batch_verify_tokens(
        &self,
        stream: &Arc<CudaStream>,
        root_tokens: &CudaSlice<u32>,
        draft_steps: &CudaSlice<u32>,
        out_verify_tokens: &mut impl DeviceOut<u32>,
        batch: usize,
        k_draft: usize,
    ) -> anyhow::Result<()> {
        let mut out_verify_tokens = out_verify_tokens.view_mut();
        let batch_i = i32::try_from(batch)?;
        let k_i = i32::try_from(k_draft)?;
        // SAFETY: caller validates token buffers hold `batch`, `k_draft * batch`, and `batch * (k_draft + 1)`.
        unsafe {
            stream
                .launch_builder(&self.pack_batch_verify_tokens)
                .arg(root_tokens)
                .arg(draft_steps)
                .arg(&mut out_verify_tokens)
                .arg(&batch_i)
                .arg(&k_i)
                .launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Quantizes BF16 `[rows, k]` (`k % 8 == 0`) to per-row symmetric INT8 (`[-127, 127]`) + F32 scales.
    pub fn quantize_int8_rows(
        &self,
        stream: &Arc<CudaStream>,
        src: &impl DeviceIn<bf16>,
        dst_q: &mut impl DeviceOut<i8>,
        dst_scale: &mut impl DeviceOut<f32>,
        rows: usize,
        k: usize,
    ) -> anyhow::Result<()> {
        if rows == 0 {
            return Ok(());
        }
        ensure!(
            k.is_multiple_of(8),
            "quantize_int8_rows requires k % 8 == 0, got {k}"
        );
        let src = src.view();
        let mut dst_q = dst_q.view_mut();
        let mut dst_scale = dst_scale.view_mut();
        ensure!(src.len() >= rows * k && dst_q.len() >= rows * k && dst_scale.len() >= rows);
        let rows_i = i32::try_from(rows)?;
        let k_i = i32::try_from(k)?;
        let grid = u32::try_from(rows.div_ceil(8))?;
        // SAFETY: buffer lengths verified above.
        unsafe {
            stream
                .launch_builder(&self.quantize_int8_rows)
                .arg(&src)
                .arg(&mut dst_q)
                .arg(&mut dst_scale)
                .arg(&rows_i)
                .arg(&k_i)
                .launch(LaunchConfig {
                    grid_dim: (grid, 1, 1),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Multi-segment (`1..=4`) `m = 1` native INT8 `dp4a` GEMV with fused SMEM input quantization.
    /// Each segment tuple is `(w_i8_ptr, w_scale_ptr, out_bf16_ptr, n_rows)`.
    pub fn linear_int8_dp4a_1row(
        &self,
        stream: &Arc<CudaStream>,
        segs: &[(u64, u64, u64, usize)],
        x_ptr: u64,
        k: usize,
    ) -> anyhow::Result<()> {
        ensure!((1..=4).contains(&segs.len()));
        ensure!(
            k.is_multiple_of(16) && k <= 8192,
            "linear_int8_dp4a_1row unsupported k={k}"
        );
        let mut w_ptrs = [0u64; 4];
        let mut s_ptrs = [0u64; 4];
        let mut o_ptrs = [0u64; 4];
        let mut n_rows = [0i32; 4];
        let mut total_blocks = 0usize;
        for (i, &(wp, sp, op, nr)) in segs.iter().enumerate() {
            w_ptrs[i] = wp;
            s_ptrs[i] = sp;
            o_ptrs[i] = op;
            n_rows[i] = i32::try_from(nr)?;
            total_blocks += nr.div_ceil(16);
        }
        let num_segs = i32::try_from(segs.len())?;
        let k_i = i32::try_from(k)?;
        // SAFETY: caller ensures device pointers match `[n_i, k]` INT8 weights, `[n_i]` scales, `[n_i]` BF16 outputs, and `[k]` BF16 input.
        unsafe {
            stream
                .launch_builder(&self.linear_int8_dp4a_1row)
                .arg(&x_ptr)
                .arg(&w_ptrs[0])
                .arg(&s_ptrs[0])
                .arg(&o_ptrs[0])
                .arg(&n_rows[0])
                .arg(&w_ptrs[1])
                .arg(&s_ptrs[1])
                .arg(&o_ptrs[1])
                .arg(&n_rows[1])
                .arg(&w_ptrs[2])
                .arg(&s_ptrs[2])
                .arg(&o_ptrs[2])
                .arg(&n_rows[2])
                .arg(&w_ptrs[3])
                .arg(&s_ptrs[3])
                .arg(&o_ptrs[3])
                .arg(&n_rows[3])
                .arg(&num_segs)
                .arg(&k_i)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(total_blocks)?, 1, 1),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: u32::try_from(k)?,
                })?;
        }
        Ok(())
    }

    /// Fused `m = 1, k = 2048` INT8 `dp4a` target LM head + greedy argmax.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors lm_head_nvfp4_argmax_1row"
    )]
    pub fn lm_head_int8_argmax_1row(
        &self,
        stream: &Arc<CudaStream>,
        w: &CudaSlice<i8>,
        w_scale: &CudaSlice<f32>,
        x: &impl DeviceIn<bf16>,
        partial_vals: &mut CudaSlice<f32>,
        partial_idxs: &mut CudaSlice<i32>,
        out_id: &mut impl DeviceOut<u32>,
        vocab: usize,
    ) -> anyhow::Result<()> {
        let tiles = vocab.div_ceil(16);
        let x = x.view();
        ensure!(x.len() >= 2048, "lm_head_int8_argmax_1row requires K=2048");
        ensure!(w.len() >= vocab * 2048 && w_scale.len() >= vocab);
        ensure!(partial_vals.len() >= tiles && partial_idxs.len() >= tiles);
        let vocab_i = i32::try_from(vocab)?;
        // SAFETY: buffer lengths verified above.
        unsafe {
            stream
                .launch_builder(&self.lm_head_int8_argmax_1row)
                .arg(w)
                .arg(w_scale)
                .arg(&x)
                .arg(&mut *partial_vals)
                .arg(&mut *partial_idxs)
                .arg(&vocab_i)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(tiles)?, 1, 1),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        self.argmax_partials(stream, partial_vals, partial_idxs, out_id, 1, tiles, tiles)
    }

    /// Multi-segment (`1..=4`) `m = 1..=32` native INT8 `dp4a` GEMV sharing pre-quantized `x_q`.
    pub fn linear_int8_dp4a_rows(
        &self,
        stream: &Arc<CudaStream>,
        x_q: &CudaSlice<i8>,
        x_scale: &CudaSlice<f32>,
        segs: &[(u64, u64, u64, usize)],
        m: usize,
        k: usize,
    ) -> anyhow::Result<()> {
        ensure!((1..=4).contains(&segs.len()));
        ensure!(
            k.is_multiple_of(16),
            "linear_int8_dp4a_rows requires k % 16 == 0, got {k}"
        );
        ensure!(x_q.len() >= m * k && x_scale.len() >= m);
        let mut w_ptrs = [0u64; 4];
        let mut s_ptrs = [0u64; 4];
        let mut o_ptrs = [0u64; 4];
        let mut n_rows = [0i32; 4];
        let mut total_blocks = 0usize;
        for (i, &(wp, sp, op, nr)) in segs.iter().enumerate() {
            w_ptrs[i] = wp;
            s_ptrs[i] = sp;
            o_ptrs[i] = op;
            n_rows[i] = i32::try_from(nr)?;
            total_blocks += nr.div_ceil(8);
        }
        let num_segs = i32::try_from(segs.len())?;
        let m_i = i32::try_from(m)?;
        let k_i = i32::try_from(k)?;
        // SAFETY: caller ensures device pointers match segment dimensions.
        unsafe {
            stream
                .launch_builder(&self.linear_int8_dp4a_rows)
                .arg(x_q)
                .arg(x_scale)
                .arg(&w_ptrs[0])
                .arg(&s_ptrs[0])
                .arg(&o_ptrs[0])
                .arg(&n_rows[0])
                .arg(&w_ptrs[1])
                .arg(&s_ptrs[1])
                .arg(&o_ptrs[1])
                .arg(&n_rows[1])
                .arg(&w_ptrs[2])
                .arg(&s_ptrs[2])
                .arg(&o_ptrs[2])
                .arg(&n_rows[2])
                .arg(&w_ptrs[3])
                .arg(&s_ptrs[3])
                .arg(&o_ptrs[3])
                .arg(&n_rows[3])
                .arg(&num_segs)
                .arg(&m_i)
                .arg(&k_i)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(total_blocks)?, 1, 1),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Native INT8 Tensor Core GEMM (`mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`) for `k % 32 == 0`.
    #[expect(clippy::too_many_arguments, reason = "GEMM operands and dimensions")]
    pub fn gemm_int8_tc(
        &self,
        stream: &Arc<CudaStream>,
        x_q: &CudaSlice<i8>,
        x_scale: &CudaSlice<f32>,
        w_q: &CudaSlice<i8>,
        w_scale: &CudaSlice<f32>,
        out: &mut impl DeviceOut<bf16>,
        m: usize,
        n: usize,
        k: usize,
    ) -> anyhow::Result<()> {
        if m == 0 || n == 0 {
            return Ok(());
        }
        ensure!(
            k.is_multiple_of(32),
            "gemm_int8_tc requires k % 32 == 0, got {k}"
        );
        let mut out = out.view_mut();
        ensure!(
            x_q.len() >= m * k
                && x_scale.len() >= m
                && w_q.len() >= n * k
                && w_scale.len() >= n
                && out.len() >= m * n
        );
        let m_i = i32::try_from(m)?;
        let n_i = i32::try_from(n)?;
        let k_i = i32::try_from(k)?;
        // SAFETY: buffer sizes verified above.
        unsafe {
            stream
                .launch_builder(&self.gemm_int8_tc_64x128)
                .arg(x_q)
                .arg(x_scale)
                .arg(w_q)
                .arg(w_scale)
                .arg(&mut out)
                .arg(&m_i)
                .arg(&n_i)
                .arg(&k_i)
                .launch(LaunchConfig {
                    grid_dim: (
                        u32::try_from(n.div_ceil(128))?,
                        u32::try_from(m.div_ceil(64))?,
                        1,
                    ),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }
}
