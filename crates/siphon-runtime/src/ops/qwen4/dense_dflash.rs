//! Qwen 4 FP8 warp-rows, DFlash 2 drafter, and grouped FP8/NVFP4 expert launchers.

use super::*;

impl Qwen4Ops {
    /// High-occupancy PDL fused shared-expert `gate_proj` + `up_proj` (FP8 `[inter, 2048]`) +
    /// SwiGLU (`rows` in `1..=8`).
    ///
    /// # Errors
    ///
    /// Returns an error if shapes are invalid or the CUDA launch fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the fused shared-expert SwiGLU CUDA kernel signature"
    )]
    pub fn shared_gate_up_swiglu_fp8_rows(
        &self,
        stream: &Arc<CudaStream>,
        gate_q: &impl DeviceIn<u8>,
        gate_s: &impl DeviceIn<f32>,
        up_q: &impl DeviceIn<u8>,
        up_s: &impl DeviceIn<f32>,
        x: &impl DeviceIn<bf16>,
        act_out: &mut impl DeviceOut<bf16>,
        rows: usize,
        inter: usize,
    ) -> anyhow::Result<()> {
        ensure!(
            (1..=128).contains(&rows),
            "shared_gate_up_swiglu_fp8_rows requires 1..=128 rows"
        );
        let gate_q = gate_q.view();
        let gate_s = gate_s.view();
        let up_q = up_q.view();
        let up_s = up_s.view();
        let x = x.view();
        let mut act_out = act_out.view_mut();
        ensure!(gate_q.len() >= inter * 2048 && gate_s.len() >= inter);
        ensure!(up_q.len() >= inter * 2048 && up_s.len() >= inter);
        ensure!(x.len() >= rows * 2048 && act_out.len() >= rows * inter);
        let (func, row_tiles) = if rows <= 8 {
            (&self.shared_gate_up_swiglu_fp8_rows, 1u32)
        } else {
            (
                &self.shared_gate_up_swiglu_fp8_rows16,
                u32::try_from(rows.div_ceil(16))?,
            )
        };
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(inter.div_ceil(4))?, row_tiles, 1),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = KernelArgs::default();
        args.ptr(&gate_q, stream)
            .ptr(&gate_s, stream)
            .ptr(&up_q, stream)
            .ptr(&up_s, stream)
            .ptr(&x, stream)
            .ptr_mut(&mut act_out, stream)
            .i32(i32::try_from(rows)?)
            .i32(i32::try_from(inter)?);
        // SAFETY: buffer shapes validated above; kernel preloads read-only weights/scales before `pdl_wait()`.
        unsafe {
            args.launch_pdl(stream, func, cfg)?;
        }
        Ok(())
    }

    /// Zero-SMEM, zero-barrier PDL FP8 warp-per-row projection for `k in {512, 2048, 4096}`,
    /// `rows in 1..=8`, up to 4 batched outputs sharing `x`.
    ///
    /// # Errors
    ///
    /// Returns an error if shapes are invalid or the CUDA launch fails.
    pub fn linear_fp8_warp_rows(
        &self,
        stream: &Arc<CudaStream>,
        segs: &[(u64, u64, u64, usize)],
        x_ptr: u64,
        rows: usize,
        k: usize,
    ) -> anyhow::Result<()> {
        ensure!(
            (1..=128).contains(&rows) && (1..=4).contains(&segs.len()),
            "linear_fp8_warp_rows requires 1..=128 rows and 1..=4 segments"
        );
        let (func, block_dim, tile_rows, row_tiles) = match (k, rows) {
            (512, 1) => (&self.linear_fp8_k512_warp_rows, BLOCK_256, 16usize, 1u32),
            (512, 2..=8) => (&self.linear_fp8_k512_warp_rows_b8, BLOCK_256, 16usize, 1u32),
            (512, 9..=128) => (
                &self.linear_fp8_k512_warp_rows16,
                BLOCK_256,
                16usize,
                u32::try_from(rows.div_ceil(16))?,
            ),
            (2048, 1..=8) if crate::gpu::is_sm89_mode() => {
                (&self.linear_fp8_k2048_warp_rows_b8, 64u32, 16usize, 1u32)
            }
            (2048, 9..=128) if crate::gpu::is_sm89_mode() => (
                &self.linear_fp8_k2048_warp_rows16,
                BLOCK_128,
                16usize,
                u32::try_from(rows.div_ceil(16))?,
            ),
            (2048, 1..=8) => (
                &self.laminar.qwen4_linear_fp8_k2048_warp_rows,
                64u32,
                16usize,
                1u32,
            ),
            (2048, 9..=128) => (
                &self.linear_fp8_k2048_warp_rows16,
                BLOCK_128,
                32usize,
                u32::try_from(rows.div_ceil(16))?,
            ),
            (4096, 1..=8) if crate::gpu::is_sm89_mode() => {
                (&self.linear_fp8_k4096_warp_rows, BLOCK_128, 16usize, 1u32)
            }
            (4096, 1) => (&self.linear_fp8_k4096_warp_rows, BLOCK_128, 8usize, 1u32),
            (4096, 2..=8) => (
                &self.linear_fp8_k4096_warp_rows_b8,
                BLOCK_128,
                16usize,
                1u32,
            ),
            (4096, 9..=128) => (
                &self.linear_fp8_k4096_warp_rows16,
                BLOCK_256,
                16usize,
                u32::try_from(rows.div_ceil(16))?,
            ),
            _ => anyhow::bail!("linear_fp8_warp_rows unsupported k={k}"),
        };
        let total_n: usize = segs.iter().map(|s| s.3).sum();
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(total_n.div_ceil(tile_rows))?, row_tiles, 1),
            block_dim: (block_dim, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = KernelArgs::default();
        for i in 0..4 {
            let (w_ptr, s_ptr, o_ptr, out_rows) = segs.get(i).copied().unwrap_or((0, 0, 0, 0));
            args.u64(w_ptr)
                .u64(s_ptr)
                .u64(o_ptr)
                .i32(i32::try_from(out_rows)?);
        }
        args.u64(x_ptr).i32(i32::try_from(rows)?);
        // SAFETY: callers validate all segment device pointers and sizes; kernel preloads only
        // read-only weights/scales before `pdl_wait()`.
        unsafe {
            args.launch_pdl(stream, func, cfg)?;
        }
        Ok(())
    }

    /// Quantizes one 128-dim BF16 leaf compressed indexer key into FP8 group `group_idx`.
    pub fn qsa_indexer_write_leaf_fp8(
        &self,
        stream: &Arc<CudaStream>,
        leaf_k_comp: &CudaSlice<bf16>,
        k_comp_fp8_ptr: u64,
        group_idx: usize,
    ) -> anyhow::Result<()> {
        let g_i = i32::try_from(group_idx)?;
        // SAFETY: `leaf_k_comp` holds 128 BF16 elements and `k_comp_fp8_ptr` holds group `group_idx`.
        unsafe {
            stream
                .launch_builder(&self.qsa_indexer_write_leaf_fp8)
                .arg(leaf_k_comp)
                .arg(&k_comp_fp8_ptr)
                .arg(&g_i)
                .launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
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
        k_comp_ptr: u64,
        idx_fp8: bool,
        leaf_k_comp_out: Option<&mut CudaSlice<bf16>>,
        selected_groups: &mut CudaSlice<i32>,
        score_scratch: &mut CudaSlice<f32>,
        start_pos_dev: &CudaSlice<i32>,
        branch_parent_ptr: Option<&CudaSlice<i32>>,
        rows: usize,
        group_budget: usize,
        max_groups: usize,
        eps: f32,
        rope_theta: f32,
        run_select: bool,
    ) -> anyhow::Result<()> {
        let idx_qk = idx_qk.view();
        let rows_i = i32::try_from(rows)?;
        let leaf_k_addr = leaf_k_comp_out.map_or(0u64, |b| b.device_ptr_mut(stream).0);
        let bp_addr = branch_parent_ptr.map_or(0u64, |b| b.device_ptr(stream).0);
        let rd_addr = rope_delta_addr(stream, start_pos_dev);
        let upd_fn = if idx_fp8 {
            &self.qsa_indexer_update_k_verify_fp8
        } else {
            &self.qsa_indexer_update_k_verify
        };
        // SAFETY: shapes validated by model allocation.
        unsafe {
            // Dense verify (`!run_select`) never reads `q_idx`; only update the compressed K cache
            // and tail history so future sparse positions have exact state.
            if run_select {
                stream
                    .launch_builder(&self.qsa_indexer_prep_q)
                    .arg(&idx_qk)
                    .arg(q_ln_w)
                    .arg(&mut *q_idx)
                    .arg(start_pos_dev)
                    .arg(&rd_addr)
                    .arg(&rows_i)
                    .arg(&eps)
                    .arg(&rope_theta)
                    .launch(LaunchConfig {
                        grid_dim: (u32::try_from(rows * 4)?, 1, 1),
                        block_dim: (BLOCK_128, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
            stream
                .launch_builder(upd_fn)
                .arg(&idx_qk)
                .arg(k_ln_w)
                .arg(idx_tail_in)
                .arg(idx_tail_hist)
                .arg(&k_comp_ptr)
                .arg(&leaf_k_addr)
                .arg(start_pos_dev)
                .arg(&bp_addr)
                .arg(&rd_addr)
                .arg(&rows_i)
                .arg(&eps)
                .arg(&rope_theta)
                .launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (BLOCK_128, 1, 1),
                    shared_mem_bytes: 0,
                })?;
            if run_select {
                self.launch_qsa_indexer_select(
                    stream,
                    q_idx,
                    k_comp_ptr,
                    idx_fp8,
                    selected_groups,
                    score_scratch,
                    start_pos_dev,
                    rows,
                    group_budget,
                    max_groups,
                )?;
            }
        }
        Ok(())
    }

    /// Gathers hashed n-gram embeddings from host-mapped BF16 table and updates 2-token history.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn ple_gather_bf16(
        &self,
        stream: &Arc<CudaStream>,
        ple_table: &impl DeviceIn<bf16>,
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
        let rows_i = i32::try_from(rows)?;
        let hpn_i = i32::try_from(heads_per_ngram)?;
        let phd_i = i32::try_from(ple_head_dim)?;
        let null_ptr = 0u64;
        // SAFETY: UVA host-mapped table and device buffers are valid for `stream`.
        unsafe {
            stream
                .launch_builder(&self.ple_gather_bf16)
                .arg(&ple_table)
                .arg(&token_ids)
                .arg(&*token_hist)
                .arg(multipliers)
                .arg(head_vocab_sizes)
                .arg(head_offsets)
                .arg(&mut out)
                .arg(&null_ptr)
                .arg(&rows_i)
                .arg(&hpn_i)
                .arg(&phd_i)
                .arg(&eos_id)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(rows)?, u32::try_from(ngram_heads)?, 1),
                    block_dim: (u32::try_from(ple_head_dim)?, 1, 1),
                    shared_mem_bytes: 0,
                })?;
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

    /// Read-only BF16 PLE gather (does NOT mutate `token_hist`; used during speculative verify).
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn ple_gather_bf16_readonly(
        &self,
        stream: &Arc<CudaStream>,
        ple_table: &impl DeviceIn<bf16>,
        token_ids: &impl DeviceIn<u32>,
        token_hist: &CudaSlice<i64>,
        multipliers: &CudaSlice<i64>,
        head_vocab_sizes: &CudaSlice<i64>,
        head_offsets: &CudaSlice<i64>,
        out: &mut impl DeviceOut<bf16>,
        branch_parent_ptr: Option<&CudaSlice<i32>>,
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
        let bp_addr = branch_parent_ptr.map_or(0u64, |b| b.device_ptr(stream).0);
        // SAFETY: UVA host-mapped table and device buffers are valid for `stream`.
        unsafe {
            stream
                .launch_builder(&self.ple_gather_bf16)
                .arg(&ple_table)
                .arg(&token_ids)
                .arg(token_hist)
                .arg(multipliers)
                .arg(head_vocab_sizes)
                .arg(head_offsets)
                .arg(&mut out)
                .arg(&bp_addr)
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

    /// Official stacked BF16 routed expert MLP + fused `+ sigmoid(shared_gate) * shared_out`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the two BF16 expert MLP CUDA kernels"
    )]
    pub fn experts_bf16(
        &self,
        stream: &Arc<CudaStream>,
        x: &impl DeviceIn<bf16>,
        topk_ids: &CudaSlice<i32>,
        topk_weights: &CudaSlice<f32>,
        gate_up_w: &CudaSlice<bf16>,
        down_w: &CudaSlice<bf16>,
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
        ensure!(hidden.is_multiple_of(8) && hidden <= 2048);
        ensure!(inter.is_multiple_of(8) && top_k * inter <= 4096);
        let rows_i = i32::try_from(rows)?;
        let tk_i = i32::try_from(top_k)?;
        let inter_i = i32::try_from(inter)?;
        let hidden_i = i32::try_from(hidden)?;

        if rows == 1 {
            // SAFETY: decode-specialized launch with verified dimensions.
            unsafe {
                stream
                    .launch_builder(&self.experts_gate_up_bf16_decode)
                    .arg(&x)
                    .arg(topk_ids)
                    .arg(gate_up_w)
                    .arg(&mut *mid)
                    .arg(&inter_i)
                    .arg(&hidden_i)
                    .launch(LaunchConfig {
                        grid_dim: (u32::try_from(top_k)?, u32::try_from(inter.div_ceil(4))?, 1),
                        block_dim: (BLOCK_128, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
                stream
                    .launch_builder(&self.experts_down_combine_bf16_decode)
                    .arg(&*mid)
                    .arg(topk_ids)
                    .arg(topk_weights)
                    .arg(down_w)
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
                    .launch_builder(&self.experts_gate_up_bf16_rows)
                    .arg(&x)
                    .arg(topk_ids)
                    .arg(gate_up_w)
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
                    .launch_builder(&self.experts_down_combine_bf16_rows)
                    .arg(&*mid)
                    .arg(topk_ids)
                    .arg(topk_weights)
                    .arg(down_w)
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

    /// Official block-128×128 FP8-E4M3 routed expert MLP + fused `+ sigmoid(shared_gate) * shared_out`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the two FP8 block-128 expert MLP CUDA kernels"
    )]
    pub fn experts_fp8_b128(
        &self,
        stream: &Arc<CudaStream>,
        x: &impl DeviceIn<bf16>,
        topk_ids: &CudaSlice<i32>,
        topk_weights: &CudaSlice<f32>,
        gate_w: &CudaSlice<u8>,
        gate_s: &CudaSlice<f32>,
        up_w: &CudaSlice<u8>,
        up_s: &CudaSlice<f32>,
        down_w: &CudaSlice<u8>,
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
        ensure!(hidden.is_multiple_of(16) && hidden <= 2048);
        ensure!(inter.is_multiple_of(16) && top_k * inter <= 4096);
        let rows_i = i32::try_from(rows)?;
        let tk_i = i32::try_from(top_k)?;
        let inter_i = i32::try_from(inter)?;
        let hidden_i = i32::try_from(hidden)?;

        if rows == 1 {
            // SAFETY: decode-specialized launch with verified dimensions.
            unsafe {
                stream
                    .launch_builder(&self.experts_gate_up_fp8_b128_decode)
                    .arg(&x)
                    .arg(topk_ids)
                    .arg(gate_w)
                    .arg(gate_s)
                    .arg(up_w)
                    .arg(up_s)
                    .arg(&mut *mid)
                    .arg(&inter_i)
                    .arg(&hidden_i)
                    .launch(LaunchConfig {
                        grid_dim: (u32::try_from(top_k)?, u32::try_from(inter.div_ceil(4))?, 1),
                        block_dim: (BLOCK_128, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
                stream
                    .launch_builder(&self.experts_down_combine_fp8_b128_decode)
                    .arg(&*mid)
                    .arg(topk_ids)
                    .arg(topk_weights)
                    .arg(down_w)
                    .arg(down_s)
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
                    .launch_builder(&self.experts_gate_up_fp8_b128_rows)
                    .arg(&x)
                    .arg(topk_ids)
                    .arg(gate_w)
                    .arg(gate_s)
                    .arg(up_w)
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
                    .launch_builder(&self.experts_down_combine_fp8_b128_rows)
                    .arg(&*mid)
                    .arg(topk_ids)
                    .arg(topk_weights)
                    .arg(down_w)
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
        }
        Ok(())
    }

    /// Exact full-vocab log-softmax evaluation over `[rows, vocab]` BF16 logits.
    /// When `out_logp` is `Some`, writes exact F32 log-probs `[rows, vocab]`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA evaluation kernel signature"
    )]
    pub fn log_softmax_eval(
        &self,
        stream: &Arc<CudaStream>,
        logits: &impl DeviceIn<bf16>,
        targets: &impl DeviceIn<u32>,
        out_logp: Option<&mut CudaSlice<f32>>,
        out_target_logp: &mut impl DeviceOut<f32>,
        out_entropy: &mut impl DeviceOut<f32>,
        out_top1_id: &mut impl DeviceOut<u32>,
        out_top1_logp: &mut impl DeviceOut<f32>,
        rows: usize,
        vocab: usize,
    ) -> anyhow::Result<()> {
        let logits = logits.view();
        let targets = targets.view();
        let mut out_target_logp = out_target_logp.view_mut();
        let mut out_entropy = out_entropy.view_mut();
        let mut out_top1_id = out_top1_id.view_mut();
        let mut out_top1_logp = out_top1_logp.view_mut();
        ensure!(logits.len() >= rows * vocab && targets.len() >= rows);
        ensure!(
            out_target_logp.len() >= rows
                && out_entropy.len() >= rows
                && out_top1_id.len() >= rows
                && out_top1_logp.len() >= rows
        );
        if let Some(lp) = &out_logp {
            ensure!(lp.len() >= rows * vocab);
        }
        let rows_i = i32::try_from(rows)?;
        let vocab_i = i32::try_from(vocab)?;
        let null_ptr: u64 = 0;
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(rows)?, 1, 1),
            block_dim: (1024, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: buffer lengths validated above; null pointer guarded in CUDA kernel.
        unsafe {
            let mut b = stream.launch_builder(&self.log_softmax_eval);
            b.arg(&logits).arg(&targets);
            if let Some(lp) = out_logp {
                b.arg(lp);
            } else {
                b.arg(&null_ptr);
            }
            b.arg(&mut out_target_logp)
                .arg(&mut out_entropy)
                .arg(&mut out_top1_id)
                .arg(&mut out_top1_logp)
                .arg(&rows_i)
                .arg(&vocab_i)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// Exact full-vocab comparison of saved F32 reference log-probs `[rows, vocab]` against
    /// BF16 test logits `[rows, vocab]`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA log-prob comparison kernel signature"
    )]
    pub fn compare_logprobs_f32(
        &self,
        stream: &Arc<CudaStream>,
        ref_logp: &impl DeviceIn<f32>,
        test_logits: &impl DeviceIn<bf16>,
        targets: &impl DeviceIn<u32>,
        out_ref_target_logp: &mut impl DeviceOut<f32>,
        out_test_target_logp: &mut impl DeviceOut<f32>,
        out_ref_entropy: &mut impl DeviceOut<f32>,
        out_test_entropy: &mut impl DeviceOut<f32>,
        out_kl_fwd: &mut impl DeviceOut<f32>,
        out_kl_rev: &mut impl DeviceOut<f32>,
        out_jsd: &mut impl DeviceOut<f32>,
        out_top1_agree: &mut impl DeviceOut<u32>,
        out_top5_hit: &mut impl DeviceOut<u32>,
        out_test_top1_id: &mut impl DeviceOut<u32>,
        rows: usize,
        vocab: usize,
    ) -> anyhow::Result<()> {
        let ref_logp = ref_logp.view();
        let test_logits = test_logits.view();
        let targets = targets.view();
        let mut out_ref_target_logp = out_ref_target_logp.view_mut();
        let mut out_test_target_logp = out_test_target_logp.view_mut();
        let mut out_ref_entropy = out_ref_entropy.view_mut();
        let mut out_test_entropy = out_test_entropy.view_mut();
        let mut out_kl_fwd = out_kl_fwd.view_mut();
        let mut out_kl_rev = out_kl_rev.view_mut();
        let mut out_jsd = out_jsd.view_mut();
        let mut out_top1_agree = out_top1_agree.view_mut();
        let mut out_top5_hit = out_top5_hit.view_mut();
        let mut out_test_top1_id = out_test_top1_id.view_mut();
        ensure!(
            ref_logp.len() >= rows * vocab
                && test_logits.len() >= rows * vocab
                && targets.len() >= rows
        );
        let rows_i = i32::try_from(rows)?;
        let vocab_i = i32::try_from(vocab)?;
        // SAFETY: buffer lengths validated above.
        unsafe {
            stream
                .launch_builder(&self.compare_logprobs_f32)
                .arg(&ref_logp)
                .arg(&test_logits)
                .arg(&targets)
                .arg(&mut out_ref_target_logp)
                .arg(&mut out_test_target_logp)
                .arg(&mut out_ref_entropy)
                .arg(&mut out_test_entropy)
                .arg(&mut out_kl_fwd)
                .arg(&mut out_kl_rev)
                .arg(&mut out_jsd)
                .arg(&mut out_top1_agree)
                .arg(&mut out_top5_hit)
                .arg(&mut out_test_top1_id)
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

    /// Collapses `[rows, hc_count, hidden]` hyper-connection hidden states via unweighted F32
    /// arithmetic mean into tap slot `tap_idx` of `taps [rows, num_taps, hidden]`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn hc_mean_tap(
        &self,
        stream: &Arc<CudaStream>,
        hyper: &impl DeviceIn<bf16>,
        taps: &mut impl DeviceOut<bf16>,
        rows: usize,
        hidden: usize,
        hc_count: usize,
        num_taps: usize,
        tap_idx: usize,
    ) -> anyhow::Result<()> {
        let hyper = hyper.view();
        let mut taps = taps.view_mut();
        ensure!(rows > 0 && hidden > 0 && hc_count > 0 && tap_idx < num_taps);
        ensure!(hyper.len() >= rows * hc_count * hidden);
        ensure!(taps.len() >= rows * num_taps * hidden);
        let rows_i = i32::try_from(rows)?;
        let hidden_i = i32::try_from(hidden)?;
        let hc_i = i32::try_from(hc_count)?;
        let num_taps_i = i32::try_from(num_taps)?;
        let tap_idx_i = i32::try_from(tap_idx)?;
        // SAFETY: buffer shapes validated above.
        unsafe {
            stream
                .launch_builder(&self.hc_mean_tap)
                .arg(&hyper)
                .arg(&mut taps)
                .arg(&rows_i)
                .arg(&hidden_i)
                .arg(&hc_i)
                .arg(&num_taps_i)
                .arg(&tap_idx_i)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(rows)?, 1, 1),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Copies a single-stream hidden state `[rows, hidden]` (`post_next_hc_mix`) into tap slot
    /// `tap_idx` of `taps [rows, num_taps, hidden]`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn copy_tap(
        &self,
        stream: &Arc<CudaStream>,
        src: &impl DeviceIn<bf16>,
        taps: &mut impl DeviceOut<bf16>,
        rows: usize,
        hidden: usize,
        num_taps: usize,
        tap_idx: usize,
    ) -> anyhow::Result<()> {
        let src = src.view();
        let mut taps = taps.view_mut();
        ensure!(rows > 0 && hidden > 0 && tap_idx < num_taps);
        ensure!(src.len() >= rows * hidden);
        ensure!(taps.len() >= rows * num_taps * hidden);
        let rows_i = i32::try_from(rows)?;
        let hidden_i = i32::try_from(hidden)?;
        let num_taps_i = i32::try_from(num_taps)?;
        let tap_idx_i = i32::try_from(tap_idx)?;
        // SAFETY: buffer shapes validated above.
        unsafe {
            stream
                .launch_builder(&self.copy_tap)
                .arg(&src)
                .arg(&mut taps)
                .arg(&rows_i)
                .arg(&hidden_i)
                .arg(&num_taps_i)
                .arg(&tap_idx_i)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(rows)?, 1, 1),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Standard RMSNorm for DFlash 2: `out = bf16((x / rms) * w)` (NO `+ 1.0`).
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn dflash2_rms_norm(
        &self,
        stream: &Arc<CudaStream>,
        x: &impl DeviceIn<bf16>,
        w: &impl DeviceIn<bf16>,
        out: &mut impl DeviceOut<bf16>,
        rows: usize,
        hidden: usize,
        eps: f32,
    ) -> anyhow::Result<()> {
        let x = x.view();
        let w = w.view();
        let mut out = out.view_mut();
        ensure!(rows > 0 && hidden > 0);
        ensure!(x.len() >= rows * hidden && w.len() >= hidden && out.len() >= rows * hidden);
        let rows_i = i32::try_from(rows)?;
        let hidden_i = i32::try_from(hidden)?;
        let mut args = KernelArgs::default();
        args.ptr(&x, stream)
            .ptr(&w, stream)
            .ptr_mut(&mut out, stream)
            .i32(rows_i)
            .i32(hidden_i)
            .f32(eps);
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(rows)?, 1, 1),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: buffer shapes validated above; `pdl_wait()` precedes all memory reads.
        unsafe {
            args.launch_pdl(stream, &self.dflash2_rms_norm, cfg)?;
        }
        Ok(())
    }

    /// Builds DFlash 2 block input `[block_size, hidden]`: row 0 is raw `embed[*anchor_ptr]`
    /// (NO embed norm) and rows `1..block_size` are raw `embed[mask_token_id]`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn dflash2_block_input(
        &self,
        stream: &Arc<CudaStream>,
        anchor_ptr: &impl DeviceIn<i32>,
        embed: &impl DeviceIn<bf16>,
        vocab: usize,
        mask_token_id: usize,
        out: &mut impl DeviceOut<bf16>,
        block_size: usize,
        hidden: usize,
    ) -> anyhow::Result<()> {
        let anchor_ptr = anchor_ptr.view();
        let embed = embed.view();
        let mut out = out.view_mut();
        ensure!(!anchor_ptr.is_empty() && block_size > 0 && hidden > 0);
        ensure!(mask_token_id < vocab && embed.len() >= vocab * hidden);
        ensure!(out.len() >= block_size * hidden);
        let vocab_i = i32::try_from(vocab)?;
        let mask_i = i32::try_from(mask_token_id)?;
        let block_i = i32::try_from(block_size)?;
        let hidden_i = i32::try_from(hidden)?;
        let mut args = KernelArgs::default();
        args.ptr(&anchor_ptr, stream)
            .ptr(&embed, stream)
            .i32(vocab_i)
            .i32(mask_i)
            .ptr_mut(&mut out, stream)
            .i32(block_i)
            .i32(hidden_i);
        let cfg = LaunchConfig {
            grid_dim: (
                u32::try_from(block_size)?,
                u32::try_from(hidden.div_ceil(BLOCK_256 as usize))?,
                1,
            ),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: buffer shapes validated above; `pdl_wait()` precedes all memory reads.
        unsafe {
            args.launch_pdl(stream, &self.dflash2_block_input, cfg)?;
        }
        Ok(())
    }

    /// Builds DMTP dual-anchor block input `[block_size, hc_count, hidden]`:
    /// row 0 = `embed[*anchor_ptr]`, row 1 = `embed[*t1_ptr] + t1_delta`, rows `2..block_size` =
    /// `embed[mask_token_id]`, repeated across `hc_count` streams, and writes `*t1_ptr` into
    /// `select_control[2]`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn dmtp_block_input(
        &self,
        stream: &Arc<CudaStream>,
        anchor_ptr: &impl DeviceIn<i32>,
        t1_ptr: &CudaSlice<u32>,
        t1_delta: &impl DeviceIn<bf16>,
        embed: &impl DeviceIn<bf16>,
        vocab: usize,
        mask_token_id: usize,
        out: &mut impl DeviceOut<bf16>,
        select_control: &mut CudaSlice<i32>,
        block_size: usize,
        hidden: usize,
        hc_count: usize,
    ) -> anyhow::Result<()> {
        let anchor_ptr = anchor_ptr.view();
        let t1_delta = t1_delta.view();
        let embed = embed.view();
        let mut out = out.view_mut();
        ensure!(!anchor_ptr.is_empty() && !t1_ptr.is_empty() && select_control.len() >= 3);
        ensure!(block_size >= 2 && hidden > 0 && hc_count > 0);
        ensure!(mask_token_id < vocab && embed.len() >= vocab * hidden);
        ensure!(t1_delta.len() >= hidden && out.len() >= block_size * hc_count * hidden);
        let vocab_i = i32::try_from(vocab)?;
        let mask_i = i32::try_from(mask_token_id)?;
        let block_i = i32::try_from(block_size)?;
        let hidden_i = i32::try_from(hidden)?;
        let hc_i = i32::try_from(hc_count)?;
        // SAFETY: buffer shapes validated above.
        unsafe {
            stream
                .launch_builder(&self.dmtp_block_input)
                .arg(&anchor_ptr)
                .arg(t1_ptr)
                .arg(&t1_delta)
                .arg(&embed)
                .arg(&vocab_i)
                .arg(&mask_i)
                .arg(&mut out)
                .arg(select_control)
                .arg(&block_i)
                .arg(&hidden_i)
                .arg(&hc_i)
                .launch(LaunchConfig {
                    grid_dim: (
                        u32::try_from(block_size)?,
                        u32::try_from(hidden.div_ceil(BLOCK_256 as usize))?,
                        1,
                    ),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// DFlash 2 2-tap grouped dynamic convolution for `side` (`0` = input mix, `1` = output mix).
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn dflash2_conv(
        &self,
        stream: &Arc<CudaStream>,
        x: &impl DeviceIn<bf16>,
        coef: &impl DeviceIn<bf16>,
        side: usize,
        base_kernel: &impl DeviceIn<bf16>,
        out: &mut impl DeviceOut<bf16>,
        rows: usize,
        hidden: usize,
        conv_group: usize,
    ) -> anyhow::Result<()> {
        self.dflash2_conv_clamped(
            stream,
            x,
            coef,
            side,
            base_kernel,
            out,
            rows,
            hidden,
            conv_group,
            0.0,
        )
    }

    /// DFlash 2 / DMTP 2-tap grouped dynamic convolution with optional symmetric output clamp
    /// `[-clip_abs, clip_abs]` when `clip_abs > 0.0`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn dflash2_conv_clamped(
        &self,
        stream: &Arc<CudaStream>,
        x: &impl DeviceIn<bf16>,
        coef: &impl DeviceIn<bf16>,
        side: usize,
        base_kernel: &impl DeviceIn<bf16>,
        out: &mut impl DeviceOut<bf16>,
        rows: usize,
        hidden: usize,
        conv_group: usize,
        clip_abs: f32,
    ) -> anyhow::Result<()> {
        let x = x.view();
        let coef = coef.view();
        let base_kernel = base_kernel.view();
        let mut out = out.view_mut();
        ensure!(
            rows > 0
                && side <= 1
                && hidden > 0
                && hidden.is_multiple_of(8)
                && conv_group > 0
                && conv_group.is_multiple_of(8)
                && hidden.is_multiple_of(conv_group)
        );
        let coeffs_per_row = 4 * (hidden / conv_group);
        ensure!(
            x.len() >= rows * hidden
                && coef.len() >= rows * coeffs_per_row
                && base_kernel.len() >= 4 * hidden
                && out.len() >= rows * hidden
        );
        let side_i = i32::try_from(side)?;
        let rows_i = i32::try_from(rows)?;
        let hidden_i = i32::try_from(hidden)?;
        let group_i = i32::try_from(conv_group)?;
        let mut args = KernelArgs::default();
        args.ptr(&x, stream)
            .ptr(&coef, stream)
            .i32(side_i)
            .ptr(&base_kernel, stream)
            .ptr_mut(&mut out, stream)
            .i32(rows_i)
            .i32(hidden_i)
            .i32(group_i)
            .f32(clip_abs);
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(rows)?, 1, 1),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: buffer shapes and alignments validated above; `pdl_wait()` precedes all memory reads.
        unsafe {
            args.launch_pdl(stream, &self.dflash2_conv, cfg)?;
        }
        Ok(())
    }

    /// DFlash 2 fused side-1 output convolution + residual add + standard RMSNorm (NO `+ 1.0`).
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn dflash2_conv_add_rms_norm(
        &self,
        stream: &Arc<CudaStream>,
        x: &impl DeviceIn<bf16>,
        coef: &impl DeviceIn<bf16>,
        base_kernel: &impl DeviceIn<bf16>,
        residual: &mut impl DeviceOut<bf16>,
        norm_w: &impl DeviceIn<bf16>,
        out: &mut impl DeviceOut<bf16>,
        rows: usize,
        hidden: usize,
        conv_group: usize,
        eps: f32,
    ) -> anyhow::Result<()> {
        let x = x.view();
        let coef = coef.view();
        let base_kernel = base_kernel.view();
        let mut residual = residual.view_mut();
        let norm_w = norm_w.view();
        let mut out = out.view_mut();
        ensure!(
            rows > 0
                && hidden > 0
                && hidden.is_multiple_of(8)
                && conv_group > 0
                && conv_group.is_multiple_of(8)
                && hidden.is_multiple_of(conv_group)
        );
        let coeffs_per_row = 4 * (hidden / conv_group);
        ensure!(
            x.len() >= rows * hidden
                && coef.len() >= rows * coeffs_per_row
                && base_kernel.len() >= 4 * hidden
                && residual.len() >= rows * hidden
                && norm_w.len() >= hidden
                && out.len() >= rows * hidden
        );
        let rows_i = i32::try_from(rows)?;
        let hidden_i = i32::try_from(hidden)?;
        let group_i = i32::try_from(conv_group)?;
        let mut args = KernelArgs::default();
        args.ptr(&x, stream)
            .ptr(&coef, stream)
            .ptr(&base_kernel, stream)
            .ptr_mut(&mut residual, stream)
            .ptr(&norm_w, stream)
            .ptr_mut(&mut out, stream)
            .i32(rows_i)
            .i32(hidden_i)
            .i32(group_i)
            .f32(eps);
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(rows)?, 1, 1),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: buffer shapes and alignments validated above; only read-only `base_kernel` and `norm_w`
        // are preloaded before `pdl_wait()`.
        unsafe {
            args.launch_pdl(stream, &self.dflash2_conv_add_rms_norm, cfg)?;
        }
        Ok(())
    }

    /// DFlash 2 per-head standard RMSNorm + NeoX RoPE (`head_dim = 128`) + sliding KV ring store.
    /// Pass `q = Some(...)` and `q_norm = Some(...)` during block draft, or `None` during context
    /// commit.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn dflash2_rope_store(
        &self,
        stream: &Arc<CudaStream>,
        q: Option<&mut CudaSlice<bf16>>,
        k: &impl DeviceIn<bf16>,
        v: &impl DeviceIn<bf16>,
        q_norm: Option<&CudaSlice<bf16>>,
        k_norm: &CudaSlice<bf16>,
        inv_freq: &CudaSlice<f32>,
        k_ring: &mut CudaSlice<bf16>,
        v_ring: &mut CudaSlice<bf16>,
        start_pos_dev: &CudaSlice<i32>,
        rows: usize,
        q_heads: usize,
        kv_heads: usize,
        ring_slots: usize,
        eps: f32,
    ) -> anyhow::Result<()> {
        const HEAD_DIM: usize = 128;
        let k = k.view();
        let v = v.view();
        ensure!(rows > 0 && kv_heads > 0 && ring_slots > 0);
        ensure!(k.len() >= rows * kv_heads * HEAD_DIM && v.len() >= rows * kv_heads * HEAD_DIM);
        ensure!(k_norm.len() >= HEAD_DIM && inv_freq.len() >= HEAD_DIM / 2);
        ensure!(
            k_ring.len() >= ring_slots * kv_heads * HEAD_DIM
                && v_ring.len() >= ring_slots * kv_heads * HEAD_DIM
        );
        ensure!(start_pos_dev.len() >= 1);
        let active_q = if let (Some(qv), Some(qn)) = (q.as_deref(), q_norm) {
            ensure!(q_heads > 0 && qv.len() >= rows * q_heads * HEAD_DIM && qn.len() >= HEAD_DIM);
            q_heads
        } else {
            ensure!(
                q.is_none() && q_norm.is_none(),
                "q and q_norm must both be Some or both be None"
            );
            0
        };
        let rows_i = i32::try_from(rows)?;
        let qh_i = i32::try_from(q_heads)?;
        let kvh_i = i32::try_from(kv_heads)?;
        let slots_i = i32::try_from(ring_slots)?;
        let mut args = KernelArgs::default();
        args.opt_mut(q, stream)
            .ptr(&k, stream)
            .ptr(&v, stream)
            .opt(q_norm, stream)
            .ptr(k_norm, stream)
            .ptr(inv_freq, stream)
            .ptr_mut(k_ring, stream)
            .ptr_mut(v_ring, stream)
            .ptr(start_pos_dev, stream)
            .i32(rows_i)
            .i32(qh_i)
            .i32(kvh_i)
            .i32(slots_i)
            .f32(eps);
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(rows)?, u32::try_from(active_q + kv_heads)?, 1),
            block_dim: (64, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: buffer shapes validated above; null pointers guarded in CUDA kernel;
        // `pdl_wait()` precedes all memory reads.
        unsafe {
            args.launch_pdl(stream, &self.dflash2_rope_store, cfg)?;
        }
        Ok(())
    }

    /// DFlash 2 sliding-window GQA block attention (`head_dim = 128`, bidirectional when
    /// `causal_block == false`, causal within block when `causal_block == true`).
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn dflash2_attention(
        &self,
        stream: &Arc<CudaStream>,
        q: &impl DeviceIn<bf16>,
        k_ring: &CudaSlice<bf16>,
        v_ring: &CudaSlice<bf16>,
        attn_out: &mut impl DeviceOut<bf16>,
        start_pos_dev: &CudaSlice<i32>,
        rows: usize,
        q_heads: usize,
        kv_heads: usize,
        sliding_window: usize,
        ring_slots: usize,
        causal_block: bool,
    ) -> anyhow::Result<()> {
        const HEAD_DIM: usize = 128;
        let q = q.view();
        let mut attn_out = attn_out.view_mut();
        ensure!(
            rows > 0
                && q_heads > 0
                && kv_heads > 0
                && q_heads.is_multiple_of(kv_heads)
                && sliding_window > 0
                && ring_slots >= sliding_window + rows
        );
        ensure!(
            q.len() >= rows * q_heads * HEAD_DIM
                && attn_out.len() >= rows * q_heads * HEAD_DIM
                && k_ring.len() >= ring_slots * kv_heads * HEAD_DIM
                && v_ring.len() >= ring_slots * kv_heads * HEAD_DIM
                && !start_pos_dev.is_empty()
        );
        let rows_i = i32::try_from(rows)?;
        let qh_i = i32::try_from(q_heads)?;
        let kvh_i = i32::try_from(kv_heads)?;
        let win_i = i32::try_from(sliding_window)?;
        let slots_i = i32::try_from(ring_slots)?;
        let causal_i: i32 = i32::from(causal_block);
        let mut args = KernelArgs::default();
        args.ptr(&q, stream)
            .ptr(k_ring, stream)
            .ptr(v_ring, stream)
            .ptr_mut(&mut attn_out, stream)
            .ptr(start_pos_dev, stream)
            .i32(rows_i)
            .i32(qh_i)
            .i32(kvh_i)
            .i32(win_i)
            .i32(slots_i)
            .i32(causal_i);
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(rows.div_ceil(8))?, u32::try_from(q_heads)?, 1),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: buffer shapes validated above; `pdl_wait()` precedes all memory reads.
        unsafe {
            args.launch_pdl(stream, &self.dflash2_attention, cfg)?;
        }
        Ok(())
    }

    /// DMTP per-head Gemma `+1` RMSNorm + 64-dim partial NeoX RoPE (`head_dim = 256`) +
    /// sliding-ring or full KV store.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn dflash2_rope_store_256(
        &self,
        stream: &Arc<CudaStream>,
        q: Option<&mut CudaSlice<bf16>>,
        k: &impl DeviceIn<bf16>,
        v: &impl DeviceIn<bf16>,
        q_norm: Option<&CudaSlice<bf16>>,
        k_norm: &CudaSlice<bf16>,
        k_ring: &mut CudaSlice<bf16>,
        v_ring: &mut CudaSlice<bf16>,
        start_pos_dev: &CudaSlice<i32>,
        rows: usize,
        q_heads: usize,
        kv_heads: usize,
        ring_slots: usize,
        eps: f32,
        rope_theta: f32,
    ) -> anyhow::Result<()> {
        const HEAD_DIM: usize = 256;
        let k = k.view();
        let v = v.view();
        ensure!(rows > 0 && kv_heads > 0 && ring_slots > 0);
        ensure!(k.len() >= rows * kv_heads * HEAD_DIM && v.len() >= rows * kv_heads * HEAD_DIM);
        ensure!(k_norm.len() >= HEAD_DIM);
        ensure!(
            k_ring.len() >= ring_slots * kv_heads * HEAD_DIM
                && v_ring.len() >= ring_slots * kv_heads * HEAD_DIM
        );
        ensure!(!start_pos_dev.is_empty());
        let active_q = if let (Some(qv), Some(qn)) = (q.as_deref(), q_norm) {
            ensure!(q_heads > 0 && qv.len() >= rows * q_heads * HEAD_DIM && qn.len() >= HEAD_DIM);
            q_heads
        } else {
            ensure!(
                q.is_none() && q_norm.is_none(),
                "q and q_norm must both be Some or both be None"
            );
            0
        };
        let rows_i = i32::try_from(rows)?;
        let qh_i = i32::try_from(q_heads)?;
        let kvh_i = i32::try_from(kv_heads)?;
        let slots_i = i32::try_from(ring_slots)?;
        let null_ptr: u64 = 0;
        // SAFETY: buffer shapes validated above; null pointers guarded in CUDA kernel.
        unsafe {
            let mut b = stream.launch_builder(&self.dflash2_rope_store_256);
            if let Some(qv) = q {
                b.arg(qv);
            } else {
                b.arg(&null_ptr);
            }
            b.arg(&k).arg(&v);
            if let Some(qn) = q_norm {
                b.arg(qn);
            } else {
                b.arg(&null_ptr);
            }
            let rd_addr = rope_delta_addr(stream, start_pos_dev);
            b.arg(k_norm)
                .arg(k_ring)
                .arg(v_ring)
                .arg(start_pos_dev)
                .arg(&rd_addr)
                .arg(&rows_i)
                .arg(&qh_i)
                .arg(&kvh_i)
                .arg(&slots_i)
                .arg(&eps)
                .arg(&rope_theta)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(rows)?, u32::try_from(active_q + kv_heads)?, 1),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// DMTP sliding-window or full GQA block attention (`head_dim = 256`) with optional fused
    /// sigmoid output gate (`attn_out = attn * sigmoid(gate)`). Pass `sliding_window == 0` for
    /// full attention (no window clamp).
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn dflash2_attention_256_gated(
        &self,
        stream: &Arc<CudaStream>,
        q: &impl DeviceIn<bf16>,
        gate: Option<&CudaSlice<bf16>>,
        k_ring: &CudaSlice<bf16>,
        v_ring: &CudaSlice<bf16>,
        attn_out: &mut impl DeviceOut<bf16>,
        start_pos_dev: &CudaSlice<i32>,
        rows: usize,
        q_heads: usize,
        kv_heads: usize,
        sliding_window: usize,
        ring_slots: usize,
        causal_block: bool,
    ) -> anyhow::Result<()> {
        const HEAD_DIM: usize = 256;
        let q = q.view();
        let mut attn_out = attn_out.view_mut();
        ensure!(
            rows > 0
                && q_heads > 0
                && kv_heads > 0
                && q_heads.is_multiple_of(kv_heads)
                && ring_slots > 0
        );
        if sliding_window > 0 {
            ensure!(ring_slots >= sliding_window + rows);
        }
        ensure!(
            q.len() >= rows * q_heads * HEAD_DIM
                && attn_out.len() >= rows * q_heads * HEAD_DIM
                && k_ring.len() >= ring_slots * kv_heads * HEAD_DIM
                && v_ring.len() >= ring_slots * kv_heads * HEAD_DIM
                && !start_pos_dev.is_empty()
        );
        if let Some(g) = gate {
            ensure!(g.len() >= rows * q_heads * HEAD_DIM);
        }
        let rows_i = i32::try_from(rows)?;
        let qh_i = i32::try_from(q_heads)?;
        let kvh_i = i32::try_from(kv_heads)?;
        let win_i = i32::try_from(sliding_window)?;
        let slots_i = i32::try_from(ring_slots)?;
        let causal_i: i32 = i32::from(causal_block);
        let null_ptr: u64 = 0;
        // SAFETY: buffer shapes validated above; null gate pointer guarded in CUDA kernel.
        unsafe {
            let mut b = stream.launch_builder(&self.dflash2_attention_256_gated);
            b.arg(&q);
            if let Some(g) = gate {
                b.arg(g);
            } else {
                b.arg(&null_ptr);
            }
            b.arg(k_ring)
                .arg(v_ring)
                .arg(&mut attn_out)
                .arg(start_pos_dev)
                .arg(&rows_i)
                .arg(&qh_i)
                .arg(&kvh_i)
                .arg(&win_i)
                .arg(&slots_i)
                .arg(&causal_i)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(rows)?, u32::try_from(q_heads)?, 1),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Expert-grouped Tensor Core MMA block-128×128 FP8-E4M3 routed expert MLP + deterministic
    /// combine + fused `+ sigmoid(shared_gate) * shared_out`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the grouped FP8-b128 expert Tensor Core pipeline arguments"
    )]
    pub fn experts_fp8_b128_grouped(
        &self,
        stream: &Arc<CudaStream>,
        x: &impl DeviceIn<bf16>,
        topk_ids: &CudaSlice<i32>,
        topk_weights: &CudaSlice<f32>,
        gate_w: &CudaSlice<u8>,
        gate_s: &CudaSlice<f32>,
        up_w: &CudaSlice<u8>,
        up_s: &CudaSlice<f32>,
        down_w: &CudaSlice<u8>,
        down_s: &CudaSlice<f32>,
        mid: &mut CudaSlice<bf16>,
        scratch: &mut Qwen4ExpertGroupScratch,
        shared_out: &impl DeviceIn<bf16>,
        shared_gate: &impl DeviceIn<bf16>,
        out: &mut impl DeviceOut<bf16>,
        rows: usize,
        top_k: usize,
        num_experts: usize,
        inter: usize,
        hidden: usize,
    ) -> anyhow::Result<()> {
        let x = x.view();
        let shared_out = shared_out.view();
        let shared_gate = shared_gate.view();
        let mut out = out.view_mut();
        let pairs = rows * top_k;
        let max_tiles = Qwen4ExpertGroupScratch::max_tiles_for(pairs, num_experts);
        ensure!(
            rows > 0
                && top_k > 0
                && num_experts > 0
                && num_experts <= 1024
                && inter.is_multiple_of(64)
                && hidden.is_multiple_of(64)
                && scratch.max_pairs >= pairs
                && scratch.max_tiles >= max_tiles
                && scratch.hidden == hidden
                && mid.len() >= pairs * inter
        );
        let pairs_i = i32::try_from(pairs)?;
        let ne_i = i32::try_from(num_experts)?;
        let rows_i = i32::try_from(rows)?;
        let tk_i = i32::try_from(top_k)?;
        let inter_i = i32::try_from(inter)?;
        let hidden_i = i32::try_from(hidden)?;
        let max_tiles_u = u32::try_from(max_tiles)?;

        if scratch.down_pair.len() < pairs * hidden {
            scratch.down_pair = stream.alloc_zeros::<bf16>(scratch.max_pairs * hidden)?;
        }
        // SAFETY: buffer dimensions and dynamic SMEM bounds validated above.
        unsafe {
            stream
                .launch_builder(&self.expert_group)
                .arg(topk_ids)
                .arg(&mut scratch.perm)
                .arg(&mut scratch.tiles)
                .arg(&mut scratch.group_counts)
                .arg(&pairs_i)
                .arg(&ne_i)
                .launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (1024, 1, 1),
                    shared_mem_bytes: 0,
                })?;
            stream
                .launch_builder(&self.experts_gate_up_fp8_b128_grouped)
                .arg(&x)
                .arg(gate_w)
                .arg(gate_s)
                .arg(up_w)
                .arg(up_s)
                .arg(&mut *mid)
                .arg(&scratch.perm)
                .arg(&scratch.tiles)
                .arg(&scratch.group_counts)
                .arg(&inter_i)
                .arg(&hidden_i)
                .arg(&tk_i)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(inter.div_ceil(64))?, max_tiles_u, 1),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: u32::try_from(GROUP_FP8_SMEM)?,
                })?;
            stream
                .launch_builder(&self.experts_down_fp8_b128_grouped)
                .arg(&*mid)
                .arg(down_w)
                .arg(down_s)
                .arg(&mut scratch.down_pair)
                .arg(&scratch.perm)
                .arg(&scratch.tiles)
                .arg(&scratch.group_counts)
                .arg(&hidden_i)
                .arg(&inter_i)
                .arg(&tk_i)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(hidden.div_ceil(128))?, max_tiles_u, 1),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: u32::try_from(GROUP_FP8_SMEM)?,
                })?;
            stream
                .launch_builder(&self.experts_combine_shared)
                .arg(&scratch.down_pair)
                .arg(topk_weights)
                .arg(&shared_out)
                .arg(&shared_gate)
                .arg(&mut out)
                .arg(&rows_i)
                .arg(&tk_i)
                .arg(&hidden_i)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(rows)?, 1, 1),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Asymmetric mixed-precision routed experts: NVFP4 `gate_proj`/`up_proj` +
    /// block-128×128 FP8 `down_proj` + fused `+ sigmoid(shared_gate) * shared_out`.
    ///
    /// # Errors
    ///
    /// Returns an error if shapes are invalid or a CUDA kernel launch fails.
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "mirrors the mixed NVFP4 gate/up + FP8-b128 down CUDA kernel launches"
    )]
    pub fn experts_nvfp4_gate_up_fp8_b128_down_with_wait(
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
        down_s: &CudaSlice<f32>,
        mid: &mut CudaSlice<bf16>,
        shared_out: &impl DeviceIn<bf16>,
        shared_gate: &impl DeviceIn<bf16>,
        out: &mut impl DeviceOut<bf16>,
        rows: usize,
        top_k: usize,
        inter: usize,
        hidden: usize,
        shared_ready: Option<&CudaEvent>,
    ) -> anyhow::Result<()> {
        let x = x.view();
        let shared_out = shared_out.view();
        let shared_gate = shared_gate.view();
        let mut out = out.view_mut();
        ensure!(hidden.is_multiple_of(16) && hidden <= 2048);
        ensure!(inter.is_multiple_of(16) && top_k * inter <= 4096);
        let rows_i = i32::try_from(rows)?;
        let tk_i = i32::try_from(top_k)?;
        let inter_i = i32::try_from(inter)?;
        let hidden_i = i32::try_from(hidden)?;

        if rows == 1 {
            let gu_cfg = LaunchConfig {
                grid_dim: (u32::try_from((top_k * inter).div_ceil(4))?, 1, 1),
                block_dim: (BLOCK_128, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut gu_args = KernelArgs::default();
            gu_args
                .ptr(&x, stream)
                .ptr(topk_ids, stream)
                .ptr(gate_w, stream)
                .ptr(gate_s, stream)
                .ptr(gate_s2, stream)
                .ptr(up_w, stream)
                .ptr(up_s, stream)
                .ptr(up_s2, stream)
                .ptr_mut(&mut *mid, stream)
                .i32(tk_i)
                .i32(inter_i)
                .i32(hidden_i);
            // SAFETY: decode-specialized PDL launch with verified dimensions.
            unsafe {
                gu_args.launch_pdl(
                    stream,
                    &self.laminar.qwen4_experts_gate_up_nvfp4_decode,
                    gu_cfg,
                )?;
            }
            if let Some(ev) = shared_ready {
                stream.wait(ev)?;
            }
            // SAFETY: `shared_out` is visible after optional `stream.wait(ev)`.
            unsafe {
                stream
                    .launch_builder(&self.experts_down_combine_fp8_b128_decode)
                    .arg(&*mid)
                    .arg(topk_ids)
                    .arg(topk_weights)
                    .arg(down_w)
                    .arg(down_s)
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
            }
            if let Some(ev) = shared_ready {
                stream.wait(ev)?;
            }
            // SAFETY: `shared_out` is visible after optional `stream.wait(ev)`.
            unsafe {
                stream
                    .launch_builder(&self.experts_down_combine_fp8_b128_rows)
                    .arg(&*mid)
                    .arg(topk_ids)
                    .arg(topk_weights)
                    .arg(down_w)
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
        }
        Ok(())
    }

    /// Expert-grouped Tensor Core MMA asymmetric routed experts: NVFP4 `gate_proj`/`up_proj` +
    /// block-128×128 FP8 `down_proj` + deterministic combine + fused shared expert.
    ///
    /// # Errors
    ///
    /// Returns an error if shapes are invalid or a CUDA kernel launch fails.
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "mirrors the grouped NVFP4 gate/up + FP8-b128 down pipeline arguments"
    )]
    pub fn experts_nvfp4_gate_up_fp8_b128_down_grouped(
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
        down_s: &CudaSlice<f32>,
        mid: &mut CudaSlice<bf16>,
        scratch: &mut Qwen4ExpertGroupScratch,
        shared_out: &impl DeviceIn<bf16>,
        shared_gate: &impl DeviceIn<bf16>,
        out: &mut impl DeviceOut<bf16>,
        rows: usize,
        top_k: usize,
        num_experts: usize,
        inter: usize,
        hidden: usize,
    ) -> anyhow::Result<()> {
        let x = x.view();
        let shared_out = shared_out.view();
        let shared_gate = shared_gate.view();
        let mut out = out.view_mut();
        let pairs = rows * top_k;
        let max_tiles = Qwen4ExpertGroupScratch::max_tiles_for(pairs, num_experts);
        ensure!(
            rows > 0
                && top_k > 0
                && num_experts > 0
                && num_experts <= 1024
                && inter.is_multiple_of(64)
                && hidden.is_multiple_of(64)
                && scratch.max_pairs >= pairs
                && scratch.max_tiles >= max_tiles
                && scratch.hidden == hidden
                && mid.len() >= pairs * inter
        );
        let pairs_i = i32::try_from(pairs)?;
        let ne_i = i32::try_from(num_experts)?;
        let rows_i = i32::try_from(rows)?;
        let tk_i = i32::try_from(top_k)?;
        let inter_i = i32::try_from(inter)?;
        let hidden_i = i32::try_from(hidden)?;
        let max_tiles_u = u32::try_from(max_tiles)?;

        let use_nvfp4_tc = if crate::gpu::is_sm89_mode() {
            rows >= 64
                && hidden.is_multiple_of(64)
                && inter.is_multiple_of(64)
                && scratch.q_val.len() >= rows * hidden
                && scratch.q_outer.len() >= rows
        } else {
            rows >= 64
                && hidden.is_multiple_of(128)
                && inter.is_multiple_of(128)
                && scratch.q_val.len() >= rows * (hidden / 2)
                && scratch.q_scales.len() >= rows * (hidden / 16)
                && scratch.q_outer.len() >= rows
        };

        // SAFETY: buffer dimensions and dynamic SMEM bounds validated above.
        unsafe {
            stream
                .launch_builder(&self.expert_group)
                .arg(topk_ids)
                .arg(&mut scratch.perm)
                .arg(&mut scratch.tiles)
                .arg(&mut scratch.group_counts)
                .arg(&pairs_i)
                .arg(&ne_i)
                .launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (1024, 1, 1),
                    shared_mem_bytes: 0,
                })?;
            if use_nvfp4_tc {
                stream
                    .launch_builder(&self.quantize_rows_nvfp4)
                    .arg(&x)
                    .arg(&rows_i)
                    .arg(&hidden_i)
                    .arg(&mut scratch.q_val)
                    .arg(&mut scratch.q_scales)
                    .arg(&mut scratch.q_outer)
                    .launch(LaunchConfig {
                        grid_dim: (u32::try_from(rows.div_ceil(8))?, 1, 1),
                        block_dim: (BLOCK_256, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
                stream
                    .launch_builder(&self.experts_gate_up_nvfp4_tc)
                    .arg(&scratch.q_val)
                    .arg(&scratch.q_scales)
                    .arg(&scratch.q_outer)
                    .arg(gate_w)
                    .arg(gate_s)
                    .arg(gate_s2)
                    .arg(up_w)
                    .arg(up_s)
                    .arg(up_s2)
                    .arg(&mut *mid)
                    .arg(&scratch.perm)
                    .arg(&scratch.tiles)
                    .arg(&scratch.group_counts)
                    .arg(&inter_i)
                    .arg(&hidden_i)
                    .arg(&tk_i)
                    .launch(LaunchConfig {
                        grid_dim: (u32::try_from(inter.div_ceil(64))?, max_tiles_u, 1),
                        block_dim: (BLOCK_256, 1, 1),
                        shared_mem_bytes: u32::try_from(group_nvfp4_tc_smem())?,
                    })?;
            } else {
                stream
                    .launch_builder(&self.experts_gate_up_nvfp4_grouped)
                    .arg(&x)
                    .arg(gate_w)
                    .arg(gate_s)
                    .arg(gate_s2)
                    .arg(up_w)
                    .arg(up_s)
                    .arg(up_s2)
                    .arg(&mut *mid)
                    .arg(&scratch.perm)
                    .arg(&scratch.tiles)
                    .arg(&scratch.group_counts)
                    .arg(&inter_i)
                    .arg(&hidden_i)
                    .arg(&tk_i)
                    .launch(LaunchConfig {
                        grid_dim: (u32::try_from(inter.div_ceil(64))?, max_tiles_u, 1),
                        block_dim: (BLOCK_256, 1, 1),
                        shared_mem_bytes: u32::try_from(GROUP_NVFP4_SMEM)?,
                    })?;
            }
            if scratch.down_pair.len() < pairs * hidden {
                scratch.down_pair = stream.alloc_zeros::<bf16>(scratch.max_pairs * hidden)?;
            }
            stream
                .launch_builder(&self.experts_down_fp8_b128_grouped)
                .arg(&*mid)
                .arg(down_w)
                .arg(down_s)
                .arg(&mut scratch.down_pair)
                .arg(&scratch.perm)
                .arg(&scratch.tiles)
                .arg(&scratch.group_counts)
                .arg(&hidden_i)
                .arg(&inter_i)
                .arg(&tk_i)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(hidden.div_ceil(128))?, max_tiles_u, 1),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: u32::try_from(GROUP_FP8_SMEM)?,
                })?;
            stream
                .launch_builder(&self.experts_combine_shared)
                .arg(&scratch.down_pair)
                .arg(topk_weights)
                .arg(&shared_out)
                .arg(&shared_gate)
                .arg(&mut out)
                .arg(&rows_i)
                .arg(&tk_i)
                .arg(&hidden_i)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(rows)?, 1, 1),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Expert-grouped Tensor Core MMA ModelOpt NVFP4 routed expert MLP + deterministic
    /// combine + fused `+ sigmoid(shared_gate) * shared_out`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the grouped NVFP4 expert Tensor Core pipeline arguments"
    )]
    pub fn experts_nvfp4_grouped(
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
        scratch: &mut Qwen4ExpertGroupScratch,
        shared_out: &impl DeviceIn<bf16>,
        shared_gate: &impl DeviceIn<bf16>,
        out: &mut impl DeviceOut<bf16>,
        rows: usize,
        top_k: usize,
        num_experts: usize,
        inter: usize,
        hidden: usize,
    ) -> anyhow::Result<()> {
        self.experts_nvfp4_grouped_with_wait(
            stream,
            x,
            topk_ids,
            topk_weights,
            gate_w,
            gate_s,
            gate_s2,
            up_w,
            up_s,
            up_s2,
            down_w,
            down_s,
            down_s2,
            mid,
            scratch,
            shared_out,
            shared_gate,
            out,
            rows,
            top_k,
            num_experts,
            inter,
            hidden,
            None,
        )
    }

    /// Grouped NVFP4 MoE with optional deferred `shared_ready` wait right before
    /// `experts_combine_shared` so an `aux_stream` shared expert overlaps behind routed
    /// gate/up/down Tensor Core GEMMs.
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "mirrors the NVFP4 grouped MoE CUDA kernels with optional deferred event wait"
    )]
    pub fn experts_nvfp4_grouped_with_wait(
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
        scratch: &mut Qwen4ExpertGroupScratch,
        shared_out: &impl DeviceIn<bf16>,
        shared_gate: &impl DeviceIn<bf16>,
        out: &mut impl DeviceOut<bf16>,
        rows: usize,
        top_k: usize,
        num_experts: usize,
        inter: usize,
        hidden: usize,
        shared_ready: Option<&CudaEvent>,
    ) -> anyhow::Result<()> {
        let x = x.view();
        let shared_out = shared_out.view();
        let shared_gate = shared_gate.view();
        let mut out = out.view_mut();
        let pairs = rows * top_k;
        let max_tiles = Qwen4ExpertGroupScratch::max_tiles_for(pairs, num_experts);
        ensure!(
            rows > 0
                && top_k > 0
                && num_experts > 0
                && num_experts <= 1024
                && inter.is_multiple_of(64)
                && hidden.is_multiple_of(64)
                && scratch.max_pairs >= pairs
                && scratch.max_tiles >= max_tiles
                && scratch.hidden == hidden
                && mid.len() >= pairs * inter
        );
        let pairs_i = i32::try_from(pairs)?;
        let ne_i = i32::try_from(num_experts)?;
        let rows_i = i32::try_from(rows)?;
        let tk_i = i32::try_from(top_k)?;
        let inter_i = i32::try_from(inter)?;
        let hidden_i = i32::try_from(hidden)?;
        let max_tiles_u = u32::try_from(max_tiles)?;

        let use_nvfp4_tc = if crate::gpu::is_sm89_mode() {
            rows >= 64
                && hidden.is_multiple_of(64)
                && inter.is_multiple_of(64)
                && scratch.q_val.len() >= (pairs * inter).max(rows * hidden)
                && scratch.q_outer.len() >= pairs
        } else {
            rows >= 64
                && hidden.is_multiple_of(128)
                && inter.is_multiple_of(128)
                && scratch.q_val.len() >= (pairs * (inter / 2)).max(rows * (hidden / 2))
                && scratch.q_scales.len() >= (pairs * (inter / 16)).max(rows * (hidden / 16))
                && scratch.q_outer.len() >= pairs
        };

        // SAFETY: buffer dimensions and dynamic SMEM bounds validated above.
        unsafe {
            stream
                .launch_builder(&self.expert_group)
                .arg(topk_ids)
                .arg(&mut scratch.perm)
                .arg(&mut scratch.tiles)
                .arg(&mut scratch.group_counts)
                .arg(&pairs_i)
                .arg(&ne_i)
                .launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (1024, 1, 1),
                    shared_mem_bytes: 0,
                })?;
            if use_nvfp4_tc {
                // Non-PDL launch on first `quantize_rows_nvfp4` guarantees `expert_group` has
                // finished writing `tiles`/`group_counts`/`perm` before `pdl_trigger()` releases
                // `experts_gate_up_nvfp4_tc`'s pre-wait weight preloads.
                stream
                    .launch_builder(&self.quantize_rows_nvfp4)
                    .arg(&x)
                    .arg(&rows_i)
                    .arg(&hidden_i)
                    .arg(&mut scratch.q_val)
                    .arg(&mut scratch.q_scales)
                    .arg(&mut scratch.q_outer)
                    .launch(LaunchConfig {
                        grid_dim: (u32::try_from(rows.div_ceil(8))?, 1, 1),
                        block_dim: (BLOCK_256, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
                let mut gu_args = KernelArgs::default();
                gu_args
                    .ptr(&scratch.q_val, stream)
                    .ptr(&scratch.q_scales, stream)
                    .ptr(&scratch.q_outer, stream)
                    .ptr(gate_w, stream)
                    .ptr(gate_s, stream)
                    .ptr(gate_s2, stream)
                    .ptr(up_w, stream)
                    .ptr(up_s, stream)
                    .ptr(up_s2, stream)
                    .ptr_mut(&mut *mid, stream)
                    .ptr(&scratch.perm, stream)
                    .ptr(&scratch.tiles, stream)
                    .ptr(&scratch.group_counts, stream)
                    .i32(inter_i)
                    .i32(hidden_i)
                    .i32(tk_i);
                gu_args.launch_pdl(
                    stream,
                    &self.experts_gate_up_nvfp4_tc,
                    LaunchConfig {
                        grid_dim: (u32::try_from(inter.div_ceil(64))?, max_tiles_u, 1),
                        block_dim: (BLOCK_256, 1, 1),
                        shared_mem_bytes: u32::try_from(group_nvfp4_tc_smem())?,
                    },
                )?;
                stream
                    .launch_builder(&self.quantize_rows_nvfp4)
                    .arg(&*mid)
                    .arg(&pairs_i)
                    .arg(&inter_i)
                    .arg(&mut scratch.q_val)
                    .arg(&mut scratch.q_scales)
                    .arg(&mut scratch.q_outer)
                    .launch(LaunchConfig {
                        grid_dim: (u32::try_from(pairs.div_ceil(8))?, 1, 1),
                        block_dim: (BLOCK_256, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
                if !crate::gpu::is_sm89_mode() && pairs >= 16_384 && hidden == 2048 && inter == 512
                {
                    // At 4096 rows the 8 routed outputs span 128 MiB. Combine 512 columns at a
                    // time so the 32 MiB of BF16 pairs and 36 MiB of down weights stay hot in
                    // Blackwell L2. Each combine finishes reading `down_pair` before the next
                    // down kernel passes `pdl_wait()` and overwrites it.
                    let width = 512usize;
                    let width_i = i32::try_from(width)?;
                    for col in (0..hidden).step_by(width) {
                        let mut dn_args = KernelArgs::default();
                        dn_args
                            .ptr(&scratch.q_val, stream)
                            .ptr(&scratch.q_scales, stream)
                            .ptr(&scratch.q_outer, stream)
                            .ptr(&down_w.slice(col * (inter / 2)..), stream)
                            .ptr(&down_s.slice(col * (inter / 16)..), stream)
                            .ptr(down_s2, stream)
                            .ptr_mut(&mut scratch.down_pair, stream)
                            .ptr(&scratch.perm, stream)
                            .ptr(&scratch.tiles, stream)
                            .ptr(&scratch.group_counts, stream)
                            .i32(hidden_i)
                            .i32(inter_i)
                            .i32(tk_i);
                        dn_args.launch_pdl(
                            stream,
                            &self.experts_down_nvfp4_tc,
                            LaunchConfig {
                                grid_dim: (u32::try_from(width.div_ceil(128))?, max_tiles_u, 1),
                                block_dim: (BLOCK_256, 1, 1),
                                shared_mem_bytes: u32::try_from(group_nvfp4_tc_smem())?,
                            },
                        )?;
                        if col == 0
                            && let Some(ev) = shared_ready
                        {
                            stream.wait(ev)?;
                        }
                        let mut comb_args = KernelArgs::default();
                        comb_args
                            .ptr(&scratch.down_pair, stream)
                            .ptr(topk_weights, stream)
                            .ptr(&shared_out.slice(col..), stream)
                            .ptr(&shared_gate, stream)
                            .ptr_mut(&mut out.slice_mut(col..), stream)
                            .i32(rows_i)
                            .i32(tk_i)
                            .i32(hidden_i)
                            .i32(width_i);
                        comb_args.launch_pdl(
                            stream,
                            &self.experts_combine_shared_slice,
                            LaunchConfig {
                                grid_dim: (u32::try_from(rows)?, 1, 1),
                                block_dim: (u32::try_from(width / 8)?.min(BLOCK_256), 1, 1),
                                shared_mem_bytes: 0,
                            },
                        )?;
                    }
                } else {
                    let mut dn_args = KernelArgs::default();
                    dn_args
                        .ptr(&scratch.q_val, stream)
                        .ptr(&scratch.q_scales, stream)
                        .ptr(&scratch.q_outer, stream)
                        .ptr(down_w, stream)
                        .ptr(down_s, stream)
                        .ptr(down_s2, stream)
                        .ptr_mut(&mut scratch.down_pair, stream)
                        .ptr(&scratch.perm, stream)
                        .ptr(&scratch.tiles, stream)
                        .ptr(&scratch.group_counts, stream)
                        .i32(hidden_i)
                        .i32(inter_i)
                        .i32(tk_i);
                    dn_args.launch_pdl(
                        stream,
                        &self.experts_down_nvfp4_tc,
                        LaunchConfig {
                            grid_dim: (u32::try_from(hidden.div_ceil(128))?, max_tiles_u, 1),
                            block_dim: (BLOCK_256, 1, 1),
                            shared_mem_bytes: u32::try_from(group_nvfp4_tc_smem())?,
                        },
                    )?;
                    if let Some(ev) = shared_ready {
                        stream.wait(ev)?;
                    }
                    let mut comb_args = KernelArgs::default();
                    comb_args
                        .ptr(&scratch.down_pair, stream)
                        .ptr(topk_weights, stream)
                        .ptr(&shared_out, stream)
                        .ptr(&shared_gate, stream)
                        .ptr_mut(&mut out, stream)
                        .i32(rows_i)
                        .i32(tk_i)
                        .i32(hidden_i);
                    comb_args.launch_pdl(
                        stream,
                        &self.experts_combine_shared,
                        LaunchConfig {
                            grid_dim: (u32::try_from(rows)?, 1, 1),
                            block_dim: (BLOCK_256, 1, 1),
                            shared_mem_bytes: 0,
                        },
                    )?;
                }
            } else {
                if scratch.down_pair.len() < pairs * hidden {
                    scratch.down_pair = stream.alloc_zeros::<bf16>(scratch.max_pairs * hidden)?;
                }
                stream
                    .launch_builder(&self.experts_gate_up_nvfp4_grouped)
                    .arg(&x)
                    .arg(gate_w)
                    .arg(gate_s)
                    .arg(gate_s2)
                    .arg(up_w)
                    .arg(up_s)
                    .arg(up_s2)
                    .arg(&mut *mid)
                    .arg(&scratch.perm)
                    .arg(&scratch.tiles)
                    .arg(&scratch.group_counts)
                    .arg(&inter_i)
                    .arg(&hidden_i)
                    .arg(&tk_i)
                    .launch(LaunchConfig {
                        grid_dim: (u32::try_from(inter.div_ceil(64))?, max_tiles_u, 1),
                        block_dim: (BLOCK_256, 1, 1),
                        shared_mem_bytes: u32::try_from(GROUP_NVFP4_SMEM)?,
                    })?;
                stream
                    .launch_builder(&self.experts_down_nvfp4_grouped)
                    .arg(&*mid)
                    .arg(down_w)
                    .arg(down_s)
                    .arg(down_s2)
                    .arg(&mut scratch.down_pair)
                    .arg(&scratch.perm)
                    .arg(&scratch.tiles)
                    .arg(&scratch.group_counts)
                    .arg(&hidden_i)
                    .arg(&inter_i)
                    .arg(&tk_i)
                    .launch(LaunchConfig {
                        grid_dim: (u32::try_from(hidden.div_ceil(128))?, max_tiles_u, 1),
                        block_dim: (BLOCK_256, 1, 1),
                        shared_mem_bytes: u32::try_from(GROUP_NVFP4_SMEM)?,
                    })?;
                if let Some(ev) = shared_ready {
                    stream.wait(ev)?;
                }
                stream
                    .launch_builder(&self.experts_combine_shared)
                    .arg(&scratch.down_pair)
                    .arg(topk_weights)
                    .arg(&shared_out)
                    .arg(&shared_gate)
                    .arg(&mut out)
                    .arg(&rows_i)
                    .arg(&tk_i)
                    .arg(&hidden_i)
                    .launch(LaunchConfig {
                        grid_dim: (u32::try_from(rows)?, 1, 1),
                        block_dim: (BLOCK_256, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
        }
        Ok(())
    }

    /// Runs HINT4L or HINT4XL routed MoE experts and fuses the weighted shared-expert output:
    /// - `rows == 1` (`hidden == 2048, inter == 512, top_k <= 8`): fused-H256 BF16→BF16 decode
    ///   (`dp4a` default, or `SIPHON_HINT4_DECODE=w4a16`) with pre-H256 DRAM weight prefetch.
    /// - `rows >= 2` (verify, batch, prefill): `qwen4_expert_group` + H256 int8 activation quant +
    ///   variable-length grouped INT8 Tensor Core MMA (`gate_up + SwiGLU`, `down`) +
    ///   `qwen4_experts_combine_shared`.
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "mirrors the routed MoE dispatch signature and handles decode + grouped prefill paths"
    )]
    pub fn experts_hint4_with_wait(
        &self,
        stream: &Arc<CudaStream>,
        variant: Hint4Variant,
        x: &impl DeviceIn<bf16>,
        topk_ids: &CudaSlice<i32>,
        topk_weights: &CudaSlice<f32>,
        gate_up_w: &CudaSlice<u8>,
        gate_up_sel: &CudaSlice<u8>,
        gate_up_s: &CudaSlice<f32>,
        down_w: &CudaSlice<u8>,
        down_sel: &CudaSlice<u8>,
        down_s: &CudaSlice<f32>,
        mid: &mut CudaSlice<bf16>,
        scratch: &mut Qwen4ExpertGroupScratch,
        shared_out: &impl DeviceIn<bf16>,
        shared_gate: &impl DeviceIn<bf16>,
        out: &mut impl DeviceOut<bf16>,
        rows: usize,
        top_k: usize,
        num_experts: usize,
        inter: usize,
        hidden: usize,
        shared_ready: Option<&CudaEvent>,
    ) -> anyhow::Result<()> {
        if rows == 1
            && hidden == crate::ops::hint4::DECODE_GATE_UP_K
            && inter == crate::ops::hint4::DECODE_DOWN_K
            && (1..=crate::ops::hint4::MAX_DECODE_TOP_K).contains(&top_k)
        {
            self.hint4.moe_gate_up_swiglu_decode(
                stream,
                variant,
                self.hint4_decode_mode,
                x,
                topk_ids,
                gate_up_w,
                gate_up_sel,
                gate_up_s,
                mid,
                num_experts,
                inter,
                top_k,
            )?;
            if let Some(ev) = shared_ready {
                stream.wait(ev)?;
            }
            let shared_out_v = shared_out.view();
            let shared_gate_v = shared_gate.view();
            return self.hint4.moe_down_combine_decode(
                stream,
                variant,
                self.hint4_decode_mode,
                &*mid,
                topk_ids,
                topk_weights,
                down_w,
                down_sel,
                down_s,
                Some(&shared_out_v),
                Some(&shared_gate_v),
                out,
                num_experts,
                hidden,
                top_k,
            );
        }

        let x_v = x.view();
        let shared_out_v = shared_out.view();
        let shared_gate_v = shared_gate.view();
        let mut out_v = out.view_mut();
        let pairs = rows * top_k;
        let max_tiles = Qwen4ExpertGroupScratch::max_tiles_for(pairs, num_experts);
        ensure!(
            rows > 0
                && top_k > 0
                && num_experts > 0
                && num_experts <= 1024
                && inter.is_multiple_of(crate::ops::hint4::BLOCK_K)
                && hidden.is_multiple_of(crate::ops::hint4::BLOCK_K)
                && scratch.max_pairs >= pairs
                && scratch.max_tiles >= max_tiles
                && scratch.hidden == hidden
                && mid.len() >= pairs * inter
                && scratch.q_val.len() >= (rows * hidden).max(pairs * inter)
                && scratch.q_outer.len()
                    >= (rows * (hidden / crate::ops::hint4::BLOCK_K))
                        .max(pairs * (inter / crate::ops::hint4::BLOCK_K)),
            "invalid HINT4 grouped MoE scratch/dims for rows={rows}, pairs={pairs}"
        );
        let pairs_i = i32::try_from(pairs)?;
        let ne_i = i32::try_from(num_experts)?;
        let rows_i = i32::try_from(rows)?;
        let tk_i = i32::try_from(top_k)?;
        let hidden_i = i32::try_from(hidden)?;

        // SAFETY: buffer dimensions validated above; `qwen4_expert_group` fills `perm`/`tiles`/`group_counts`.
        unsafe {
            stream
                .launch_builder(&self.expert_group)
                .arg(topk_ids)
                .arg(&mut scratch.perm)
                .arg(&mut scratch.tiles)
                .arg(&mut scratch.group_counts)
                .arg(&pairs_i)
                .arg(&ne_i)
                .launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (1024, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        self.hint4.h256_quant_b256f_rm(
            stream,
            &x_v,
            &mut scratch.q_val,
            &mut scratch.q_outer,
            rows,
            hidden,
        )?;
        self.hint4.moe_gate_up_swiglu_grouped(
            stream,
            variant,
            &scratch.q_val,
            &scratch.q_outer,
            gate_up_w,
            gate_up_sel,
            gate_up_s,
            mid,
            &scratch.perm,
            &scratch.tiles,
            &scratch.group_counts,
            max_tiles,
            inter,
            hidden,
            top_k,
        )?;
        self.hint4.h256_quant_b256f_rm(
            stream,
            &*mid,
            &mut scratch.q_val,
            &mut scratch.q_outer,
            pairs,
            inter,
        )?;
        self.hint4.moe_down_grouped(
            stream,
            variant,
            &scratch.q_val,
            &scratch.q_outer,
            down_w,
            down_sel,
            down_s,
            &mut scratch.down_pair,
            &scratch.perm,
            &scratch.tiles,
            &scratch.group_counts,
            max_tiles,
            hidden,
            inter,
        )?;
        if let Some(ev) = shared_ready {
            stream.wait(ev)?;
        }
        // SAFETY: `down_pair` holds `[pairs, hidden]` BF16 outputs written by `moe_down_grouped`,
        // which calls `pdl_trigger()` so `experts_combine_shared` overlaps via `pdl_wait()`.
        let mut comb_args = KernelArgs::default();
        comb_args
            .ptr(&scratch.down_pair, stream)
            .ptr(topk_weights, stream)
            .ptr(&shared_out_v, stream)
            .ptr(&shared_gate_v, stream)
            .ptr_mut(&mut out_v, stream)
            .i32(rows_i)
            .i32(tk_i)
            .i32(hidden_i);
        unsafe {
            comb_args.launch_pdl(
                stream,
                &self.experts_combine_shared,
                LaunchConfig {
                    grid_dim: (u32::try_from(rows)?, 1, 1),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: 0,
                },
            )?;
        }
        Ok(())
    }

    /// In-place rank-`k` output-space directional projection:
    /// `y[row] <- y[row] - strength * B (B^T y[row])`.
    ///
    /// `y` is `[rows, hidden]` BF16 and `basis` is `[rank, hidden]` F32 (row-major).
    ///
    /// # Errors
    ///
    /// Returns an error if dimensions are inconsistent, `rank > 32`, or the launch fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn project_out_basis(
        &self,
        stream: &Arc<CudaStream>,
        y: &mut impl DeviceOut<bf16>,
        basis: &impl DeviceIn<f32>,
        rows: usize,
        hidden: usize,
        rank: usize,
        strength: f32,
    ) -> anyhow::Result<()> {
        if rows == 0 || rank == 0 || strength == 0.0 {
            return Ok(());
        }
        let mut y = y.view_mut();
        let basis = basis.view();
        ensure!(
            rank <= 32,
            "project_out_basis supports rank <= 32, got {rank}"
        );
        ensure!(
            y.len() >= rows * hidden && basis.len() == rank * hidden,
            "project_out_basis shape mismatch: y={} basis={} rows={rows} hidden={hidden} rank={rank}",
            y.len(),
            basis.len()
        );
        let rows_i = i32::try_from(rows)?;
        let hidden_i = i32::try_from(hidden)?;
        let rank_i = i32::try_from(rank)?;
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(rows)?, 1, 1),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = KernelArgs::default();
        args.ptr_mut(&mut y, stream)
            .ptr(&basis, stream)
            .i32(rows_i)
            .i32(hidden_i)
            .i32(rank_i)
            .f32(strength);
        // SAFETY: buffer lengths and rank bounds validated above; kernel preloads read-only `basis`
        // before `pdl_wait()`.
        unsafe {
            args.launch_pdl(stream, &self.project_out_basis, cfg)?;
        }
        Ok(())
    }

    /// Multi-slot batched PLE gather (FP8) + history update across `batch` independent sequences.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the batched PLE gather + update CUDA kernel signatures"
    )]
    pub fn ple_gather_fp8_batch(
        &self,
        stream: &Arc<CudaStream>,
        ple_table: &impl DeviceIn<u8>,
        ple_weight_scale: f32,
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
                .launch_builder(&self.ple_gather_fp8_batch)
                .arg(&ple_table)
                .arg(&ple_weight_scale)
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
}
