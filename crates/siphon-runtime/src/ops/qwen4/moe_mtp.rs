//! Qwen 4 MoE routing/experts, speculative accept/commit, LM head, and verify launchers.

use super::*;

impl Qwen4Ops {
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
        let grid_x = if total.is_multiple_of(8) {
            (total / 8).div_ceil(BLOCK_256 as usize)
        } else {
            total.div_ceil(BLOCK_256 as usize)
        };
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(grid_x)?, 1, 1),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        let total_i = i32::try_from(total)?;
        let mut args = KernelArgs::default();
        args.ptr(&gate, stream)
            .ptr(&up, stream)
            .ptr_mut(&mut out, stream)
            .i32(total_i);
        // SAFETY: buffers sized for `total`; `pdl_wait()` precedes all memory reads.
        unsafe {
            args.launch_pdl(stream, &self.swiglu, cfg)?;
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
        self.experts_nvfp4_with_wait(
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
            shared_out,
            shared_gate,
            out,
            rows,
            top_k,
            inter,
            hidden,
            None,
        )
    }

    /// ModelOpt NVFP4 routed expert MLP + fused `+ sigmoid(shared_gate) * shared_out`, optionally
    /// waiting on `shared_ready` right before the down+combine kernel reads `shared_out` so the
    /// independent shared expert can run concurrently on an auxiliary stream during `gate_up`.
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "mirrors the two expert MLP CUDA kernels plus optional side-stream sync event"
    )]
    pub fn experts_nvfp4_with_wait(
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
        shared_ready: Option<&CudaEvent>,
    ) -> anyhow::Result<()> {
        let x = x.view();
        let shared_out = shared_out.view();
        let shared_gate = shared_gate.view();
        let mut out = out.view_mut();
        let rows_i = i32::try_from(rows)?;
        let tk_i = i32::try_from(top_k)?;
        let inter_i = i32::try_from(inter)?;
        let hidden_i = i32::try_from(hidden)?;

        let down_tiles = hidden.div_ceil(4);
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

            // SAFETY: decode-specialized PDL launches with verified dimensions; no pre-wait global loads.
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
            self.laminar
                .launch_stdlib_qwen4_experts_down_combine_nvfp4_decode(
                    stream,
                    (u32::try_from(down_tiles)?, 1, 1),
                    &*mid,
                    topk_ids,
                    topk_weights,
                    down_w,
                    down_s,
                    down_s2,
                    &shared_out,
                    &shared_gate,
                    &mut out,
                    tk_i,
                    inter_i,
                    hidden_i,
                )?;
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
            // SAFETY: multi-row launch with verified dimensions.
            unsafe {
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
                        grid_dim: (u32::try_from(rows)?, u32::try_from(down_tiles)?, 1),
                        block_dim: (BLOCK_128, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
        }
        Ok(())
    }

    /// Signals the host CPU AVX-512 MoE worker pool to evaluate `num_slots` routed experts
    /// (`topk_ids[start_slot..start_slot+num_slots]`) for a `B=1` decode layer.
    ///
    /// Safe inside CUDA graphs: increments `seq_counter` on-device before ringing `req_seq`.
    ///
    /// # Errors
    ///
    /// Returns an error if arguments exceed `i32` bounds or the CUDA launch fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "doorbell send forwards input activations, routing buffers, and layer descriptors"
    )]
    pub fn cpu_moe_doorbell_send(
        &self,
        stream: &Arc<CudaStream>,
        x: &impl DeviceIn<bf16>,
        topk_ids: &CudaSlice<i32>,
        topk_weights: &CudaSlice<f32>,
        seq_counter: &mut CudaSlice<u32>,
        doorbell: &mut CudaSlice<u8>,
        layer_idx: usize,
        start_slot: usize,
        num_slots: usize,
        inter: usize,
        hidden: usize,
    ) -> anyhow::Result<()> {
        let x = x.view();
        let cfg = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (BLOCK_128, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = KernelArgs::default();
        args.ptr(&x, stream)
            .ptr(topk_ids, stream)
            .ptr(topk_weights, stream)
            .ptr_mut(seq_counter, stream)
            .ptr_mut(doorbell, stream)
            .i32(i32::try_from(layer_idx)?)
            .i32(i32::try_from(start_slot)?)
            .i32(i32::try_from(num_slots)?)
            .i32(i32::try_from(inter)?)
            .i32(i32::try_from(hidden)?);
        // SAFETY: `pdl_wait()` precedes all global loads in `qwen4_cpu_moe_doorbell_send`.
        unsafe { args.launch_pdl(stream, &self.cpu_moe_doorbell_send, cfg) }
    }

    /// Spins on the host CPU AVX-512 MoE doorbell completion (`done_seq == *seq_counter`) and
    /// combines the CPU routed-expert output with `sigmoid(shared_gate) * shared_out` (or adds
    /// onto an existing GPU partial `out` when `accumulate_out` is `true`).
    ///
    /// # Errors
    ///
    /// Returns an error if `hidden` exceeds `i32` bounds or the CUDA launch fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "combines CPU doorbell output with shared-expert buffers or partial GPU output"
    )]
    pub fn cpu_moe_wait_combine(
        &self,
        stream: &Arc<CudaStream>,
        seq_counter: &CudaSlice<u32>,
        doorbell: &CudaSlice<u8>,
        shared_out: &impl DeviceIn<bf16>,
        shared_gate: &impl DeviceIn<bf16>,
        out: &mut impl DeviceOut<bf16>,
        hidden: usize,
        accumulate_out: bool,
    ) -> anyhow::Result<()> {
        let shared_out = shared_out.view();
        let shared_gate = shared_gate.view();
        let mut out = out.view_mut();
        let hidden_i = i32::try_from(hidden)?;
        let accum_i = i32::from(accumulate_out);
        // SAFETY: `seq_counter` and `doorbell` are valid device-mapped allocations.
        unsafe {
            stream
                .launch_builder(&self.cpu_moe_wait_combine)
                .arg(seq_counter)
                .arg(doorbell)
                .arg(&shared_out)
                .arg(&shared_gate)
                .arg(&mut out)
                .arg(&hidden_i)
                .arg(&accum_i)
                .launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Fused multi-row (`rows = 2..=8`, `num_experts = 256`, `top_k = 8`) softmax top-k router +
    /// ascending-ID expert deduplication for [`Self::experts_nvfp4_dedup`].
    ///
    /// # Errors
    ///
    /// Returns an error if shapes are invalid or the CUDA launch fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the fused router + dedup CUDA kernel signature"
    )]
    pub fn moe_router_dedup_256(
        &self,
        stream: &Arc<CudaStream>,
        logits: &impl DeviceIn<bf16>,
        topk_ids: &mut CudaSlice<i32>,
        topk_weights: &mut CudaSlice<f32>,
        dedup_meta: &mut CudaSlice<u32>,
        dedup_count: &mut CudaSlice<i32>,
        rows: usize,
        norm_topk: bool,
    ) -> anyhow::Result<()> {
        ensure!(
            (2..=64).contains(&rows),
            "moe_router_dedup_256 requires rows in 2..=64"
        );
        let logits = logits.view();
        ensure!(logits.len() >= rows * 256);
        ensure!(topk_ids.len() >= rows * 8 && topk_weights.len() >= rows * 8);
        let max_unique = (rows * 8).min(256);
        ensure!(dedup_meta.len() >= max_unique * 12 && dedup_count.len() >= 2);
        let rows_i = i32::try_from(rows)?;
        let norm_i = i32::from(norm_topk);
        let block_threads = u32::try_from(rows.clamp(8, 32) * 32)?;
        let cfg = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (block_threads, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = KernelArgs::default();
        args.ptr(&logits, stream)
            .ptr_mut(topk_ids, stream)
            .ptr_mut(topk_weights, stream)
            .ptr_mut(dedup_meta, stream)
            .ptr_mut(dedup_count, stream)
            .i32(rows_i)
            .i32(norm_i);
        // SAFETY: buffer shapes validated above; no pre-wait global loads.
        unsafe {
            args.launch_pdl(stream, &self.laminar.qwen4_moe_router_dedup_256, cfg)?;
        }
        Ok(())
    }

    /// Deduplicated multi-row (`rows = 2..=8`, `hidden = 2048`, `inter = 512`, `top_k = 8`) NVFP4
    /// routed expert MLP + deterministic slot-order combine + fused shared expert add.
    /// Bit-exact match with `rows == 1` [`Self::experts_nvfp4`].
    ///
    /// # Errors
    ///
    /// Returns an error if shapes are invalid or any CUDA launch fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the three deduplicated expert MLP CUDA kernels"
    )]
    pub fn experts_nvfp4_dedup(
        &self,
        stream: &Arc<CudaStream>,
        x: &impl DeviceIn<bf16>,
        dedup_meta: &CudaSlice<u32>,
        dedup_count: &CudaSlice<i32>,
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
        down_part: &mut CudaSlice<bf16>,
        shared_out: &impl DeviceIn<bf16>,
        shared_gate: &impl DeviceIn<bf16>,
        out: &mut impl DeviceOut<bf16>,
        rows: usize,
        inter: usize,
        hidden: usize,
    ) -> anyhow::Result<()> {
        self.experts_nvfp4_dedup_with_wait(
            stream,
            x,
            dedup_meta,
            dedup_count,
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
            down_part,
            shared_out,
            shared_gate,
            out,
            rows,
            inter,
            hidden,
            None,
            false,
        )
    }

    /// Deduplicated multi-row NVFP4 routed expert MLP with optional `shared_ready` wait right
    /// before `experts_reduce_shared` reads `shared_out`.
    ///
    /// # Errors
    ///
    /// Returns an error if shapes are invalid or any CUDA launch fails.
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "mirrors the three deduplicated expert MLP CUDA kernels plus SIMT/MMA dispatch and optional sync event"
    )]
    pub fn experts_nvfp4_dedup_with_wait(
        &self,
        stream: &Arc<CudaStream>,
        x: &impl DeviceIn<bf16>,
        dedup_meta: &CudaSlice<u32>,
        dedup_count: &CudaSlice<i32>,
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
        down_part: &mut CudaSlice<bf16>,
        shared_out: &impl DeviceIn<bf16>,
        shared_gate: &impl DeviceIn<bf16>,
        out: &mut impl DeviceOut<bf16>,
        rows: usize,
        inter: usize,
        hidden: usize,
        shared_ready: Option<&CudaEvent>,
        exact_simt: bool,
    ) -> anyhow::Result<()> {
        ensure!(
            (2..=64).contains(&rows) && hidden == 2048 && inter == 512,
            "experts_nvfp4_dedup requires rows in 2..=64, hidden=2048, inter=512"
        );
        ensure!(dedup_count.len() >= 2, "dedup_count requires >= 2 entries");
        let x = x.view();
        let shared_out = shared_out.view();
        let shared_gate = shared_gate.view();
        let mut out = out.view_mut();
        let max_unique = u32::try_from((rows * 8).min(256))?;
        let rows_i = i32::try_from(rows)?;
        let inter_i = i32::try_from(inter)?;
        let hidden_i = i32::try_from(hidden)?;

        let red_cfg = LaunchConfig {
            grid_dim: (u32::try_from(rows)?, u32::try_from(hidden / 256)?, 1),
            block_dim: (32, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut red_args = KernelArgs::default();
        red_args
            .ptr(&*down_part, stream)
            .ptr(topk_weights, stream)
            .ptr(&shared_out, stream)
            .ptr(&shared_gate, stream)
            .ptr_mut(&mut out, stream)
            .i32(rows_i)
            .i32(hidden_i);
        // For `rows <= 8`, wait for forked `shared_out` BEFORE `experts_gate_up` (shared expert
        // finishes ~4 us ahead of `moe_router_dedup`) so `gate_up -> down -> reduce_shared` forms
        // an unbroken 3-kernel PDL chain. For `rows > 8`, shared expert (`ceil(rows/16)` strips)
        // takes longer than the 1-CTA router, so defer waiting until right before `reduce_shared`
        // so `experts_gate_up` and `experts_down` overlap fully with the shared expert on `aux_stream`.
        if rows <= 8
            && let Some(ev) = shared_ready
        {
            stream.wait(ev)?;
        }
        let dn_grid = (u32::try_from(hidden / 32)?, max_unique, 1);
        if rows <= 8 || (exact_simt && rows <= 32) {
            // Keep `rows <= 8` (and `exact_simt` speculative verify up to `w = 32`) on pure SIMT
            // for 100% 0-ULP parity with `B = 1` (and faster than mma16 on `MTP_FUSED_R16`).
            let gu_grid = (u32::try_from(inter / 8)?, max_unique, 1);
            self.laminar.launch_qwen4_experts_gate_up_nvfp4_dedup(
                stream,
                gu_grid,
                &x,
                dedup_meta,
                dedup_count,
                gate_w,
                gate_s,
                gate_s2,
                up_w,
                up_s,
                up_s2,
                mid,
                inter_i,
                hidden_i,
            )?;
            self.laminar.launch_qwen4_experts_down_nvfp4_dedup(
                stream,
                dn_grid,
                &*mid,
                dedup_meta,
                dedup_count,
                down_w,
                down_s,
                down_s2,
                down_part,
                inter_i,
                hidden_i,
            )?;
        } else {
            let gu_grid = (u32::try_from(inter / 32)?, max_unique, 1);
            if rows <= 16 {
                self.laminar
                    .launch_qwen4_experts_gate_up_nvfp4_dedup_mma16(
                        stream,
                        gu_grid,
                        &x,
                        dedup_meta,
                        dedup_count,
                        gate_w,
                        gate_s,
                        gate_s2,
                        up_w,
                        up_s,
                        up_s2,
                        mid,
                        inter_i,
                        hidden_i,
                    )?;
                self.laminar.launch_qwen4_experts_down_nvfp4_dedup_mma16(
                    stream,
                    dn_grid,
                    &*mid,
                    dedup_meta,
                    dedup_count,
                    down_w,
                    down_s,
                    down_s2,
                    down_part,
                    inter_i,
                    hidden_i,
                )?;
            } else if rows <= 32 {
                self.laminar
                    .launch_qwen4_experts_gate_up_nvfp4_dedup_mma32(
                        stream,
                        gu_grid,
                        &x,
                        dedup_meta,
                        dedup_count,
                        gate_w,
                        gate_s,
                        gate_s2,
                        up_w,
                        up_s,
                        up_s2,
                        mid,
                        inter_i,
                        hidden_i,
                    )?;
                self.laminar.launch_qwen4_experts_down_nvfp4_dedup_mma32(
                    stream,
                    dn_grid,
                    &*mid,
                    dedup_meta,
                    dedup_count,
                    down_w,
                    down_s,
                    down_s2,
                    down_part,
                    inter_i,
                    hidden_i,
                )?;
            } else {
                self.laminar
                    .launch_qwen4_experts_gate_up_nvfp4_dedup_mma64(
                        stream,
                        gu_grid,
                        &x,
                        dedup_meta,
                        dedup_count,
                        gate_w,
                        gate_s,
                        gate_s2,
                        up_w,
                        up_s,
                        up_s2,
                        mid,
                        inter_i,
                        hidden_i,
                    )?;
                self.laminar.launch_qwen4_experts_down_nvfp4_dedup_mma64(
                    stream,
                    dn_grid,
                    &*mid,
                    dedup_meta,
                    dedup_count,
                    down_w,
                    down_s,
                    down_s2,
                    down_part,
                    inter_i,
                    hidden_i,
                )?;
            }
        }
        if rows > 8
            && let Some(ev) = shared_ready
        {
            stream.wait(ev)?;
        }
        // SAFETY: buffer shapes validated above; `shared_out` is visible before `experts_reduce_shared`.
        unsafe {
            red_args.launch_pdl(stream, &self.experts_reduce_shared, red_cfg)?;
        }
        Ok(())
    }

    /// Packs `verify_tokens = [root_token, draft_tokens[0..k], optional leaf_token]` and writes
    /// `pos_dev[0] = start_pos` and `branch_parent_dev[0] = branch_parent` in a single GPU launch.
    /// When `last_draft_tok` is `Some`, also reads its scalar token into both `draft_tokens[k - 1]`
    /// and `verify_tokens[k]`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the qwen4_pack_mtp_verify_tokens CUDA kernel signature"
    )]
    pub fn pack_mtp_verify_tokens(
        &self,
        stream: &Arc<CudaStream>,
        root_token: u32,
        draft_tokens: &mut CudaSlice<u32>,
        last_draft_tok: Option<&CudaSlice<u32>>,
        verify_tokens: &mut CudaSlice<u32>,
        pos_dev: &mut CudaSlice<i32>,
        branch_parent_dev: Option<&mut CudaSlice<i32>>,
        start_pos: usize,
        k: usize,
        leaf_token: Option<u32>,
        branch_parent: usize,
    ) -> anyhow::Result<()> {
        ensure!(
            k + usize::from(leaf_token.is_some()) <= 31,
            "pack_mtp_verify_tokens supports k + leaf <= 31, got k={k} leaf={}",
            leaf_token.is_some()
        );
        let start_pos_i = i32::try_from(start_pos)?;
        let k_i = i32::try_from(k)?;
        let has_leaf_i = i32::from(leaf_token.is_some());
        let leaf_tok = leaf_token.unwrap_or(0u32);
        let bp_i = i32::try_from(branch_parent)?;
        let bp_ptr = branch_parent_dev.map_or(0u64, |b| b.device_ptr_mut(stream).0);
        let last_ptr = last_draft_tok.map_or(0u64, |t| t.device_ptr(stream).0);
        let mut args = KernelArgs::default();
        args.u32(root_token)
            .ptr_mut(draft_tokens, stream)
            .u64(last_ptr)
            .ptr_mut(verify_tokens, stream)
            .ptr_mut(pos_dev, stream)
            .u64(bp_ptr)
            .i32(start_pos_i)
            .i32(k_i)
            .i32(has_leaf_i)
            .u32(leaf_tok)
            .i32(bp_i);
        // SAFETY: `qwen4_pack_mtp_verify_tokens` waits on PDL before all global loads/stores;
        // `verify_tokens` holds `>= k + 1 + has_leaf`, `draft_tokens >= k`, `pos_dev >= 1`.
        unsafe {
            args.launch_pdl(
                stream,
                &self.pack_mtp_verify_tokens,
                LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (32, 1, 1),
                    shared_mem_bytes: 0,
                },
            )?;
        }
        Ok(())
    }

    /// Single-kernel inter-draft chaining for MTP Phase A: copies `hyper_out -> hyper_in`,
    /// feeds `pending_t1_tok -> token_ids[0]`, optionally writes `draft_tokens[prev_draft_slot]`,
    /// and updates `mtp_pos_dev` + optional `mtp_sample_pos_dev`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the qwen4_mtp_chain_step CUDA kernel signature"
    )]
    pub fn mtp_chain_step(
        &self,
        stream: &Arc<CudaStream>,
        hyper_out: &CudaSlice<bf16>,
        hyper_in: &mut impl DeviceOut<bf16>,
        pending_t1_tok: &CudaSlice<u32>,
        token_ids: &mut impl DeviceOut<u32>,
        draft_tokens: Option<&mut CudaSlice<u32>>,
        mtp_pos_dev: &mut CudaSlice<i32>,
        mtp_sample_pos_dev: Option<&mut CudaSlice<i32>>,
        hc_h: usize,
        prev_draft_slot: Option<usize>,
        cur_mtp_pos: usize,
        cur_sample_pos: usize,
        rope_delta: i32,
    ) -> anyhow::Result<()> {
        let mut hyper_in = hyper_in.view_mut();
        let mut token_ids = token_ids.view_mut();
        ensure!(hyper_out.len() >= hc_h && hyper_in.len() >= hc_h && hc_h.is_multiple_of(8));
        let hc_h_i = i32::try_from(hc_h)?;
        let prev_slot_i = match prev_draft_slot {
            Some(s) => i32::try_from(s)?,
            None => -1,
        };
        let cur_mtp_pos_i = i32::try_from(cur_mtp_pos)?;
        let cur_sample_pos_i = i32::try_from(cur_sample_pos)?;
        let draft_ptr = draft_tokens.map_or(0u64, |d| d.device_ptr_mut(stream).0);
        let sample_pos_ptr = mtp_sample_pos_dev.map_or(0u64, |p| p.device_ptr_mut(stream).0);
        let mut args = KernelArgs::default();
        args.ptr(hyper_out, stream)
            .ptr_mut(&mut hyper_in, stream)
            .ptr(pending_t1_tok, stream)
            .ptr_mut(&mut token_ids, stream)
            .u64(draft_ptr)
            .ptr_mut(mtp_pos_dev, stream)
            .u64(sample_pos_ptr)
            .i32(hc_h_i)
            .i32(prev_slot_i)
            .i32(cur_mtp_pos_i)
            .i32(cur_sample_pos_i)
            .i32(rope_delta);
        // SAFETY: `qwen4_mtp_chain_step` executes `pdl_wait()` before all global accesses;
        // `hyper_out`/`hyper_in` hold `>= hc_h` (8-aligned), `token_ids >= 1`, `mtp_pos_dev >= 2`.
        unsafe {
            args.launch_pdl(
                stream,
                &self.mtp_chain_step,
                LaunchConfig {
                    grid_dim: (4, 1, 1),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: 0,
                },
            )?;
        }
        Ok(())
    }

    /// GPU-side speculative acceptance + Phase C input staging (1 warp, PDL-chained after verify).
    /// Writes `slot_dev[0] = accepted`, updates `ple_hist_out[0..2]`, populates `token_ids_out`
    /// and MTP position buffers for zero-copy `MTP_FUSED`, and packs `[accepted, keep, emitted...,
    /// optional last_conf_bits]` into `accept_out_dev[0..11]` for a single 44-byte D2H readback.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the qwen4_spec_accept CUDA kernel signature"
    )]
    pub fn spec_accept(
        &self,
        stream: &Arc<CudaStream>,
        root_token: u32,
        draft_tokens: &CudaSlice<u32>,
        target_preds_ptr: u64,
        last_conf_dev: Option<&CudaSlice<f32>>,
        drafted: usize,
        old_pos: usize,
        post0_mtp_pos: usize,
        rope_delta: i32,
        ple_hist: [i64; 2],
        slot_dev: &mut CudaSlice<i32>,
        ple_hist_out: &mut CudaSlice<i64>,
        token_ids_out: &mut CudaSlice<u32>,
        mtp_pos_dev: Option<&mut CudaSlice<i32>>,
        mtp_sample_pos_dev: Option<&mut CudaSlice<i32>>,
        accept_out_dev: &mut CudaSlice<u32>,
    ) -> anyhow::Result<()> {
        ensure!(
            drafted <= 7,
            "spec_accept supports drafted <= 7, got {drafted}"
        );
        ensure!(accept_out_dev.len() >= 11 && !slot_dev.is_empty() && ple_hist_out.len() >= 2);
        let drafted_i = i32::try_from(drafted)?;
        let old_pos_i = i32::try_from(old_pos)?;
        let post0_i = i32::try_from(post0_mtp_pos)?;
        let last_conf_ptr = last_conf_dev.map_or(0u64, |c| c.device_ptr(stream).0);
        let mtp_pos_ptr = mtp_pos_dev.map_or(0u64, |p| p.device_ptr_mut(stream).0);
        let mtp_sample_ptr = mtp_sample_pos_dev.map_or(0u64, |p| p.device_ptr_mut(stream).0);
        let mut args = KernelArgs::default();
        args.u32(root_token)
            .ptr(draft_tokens, stream)
            .u64(target_preds_ptr)
            .u64(last_conf_ptr)
            .i32(drafted_i)
            .i32(old_pos_i)
            .i32(post0_i)
            .i32(rope_delta)
            .u64(ple_hist[0].cast_unsigned())
            .u64(ple_hist[1].cast_unsigned())
            .ptr_mut(slot_dev, stream)
            .ptr_mut(ple_hist_out, stream)
            .ptr_mut(token_ids_out, stream)
            .u64(mtp_pos_ptr)
            .u64(mtp_sample_ptr)
            .ptr_mut(accept_out_dev, stream);
        // SAFETY: `qwen4_spec_accept` executes `pdl_wait()` before all global accesses;
        // `target_preds_ptr` points to >= `drafted + 1` u32/i32 tokens, `draft_tokens >= drafted`.
        unsafe {
            args.launch_pdl(
                stream,
                &self.spec_accept,
                LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (32, 1, 1),
                    shared_mem_bytes: 0,
                },
            )?;
        }
        Ok(())
    }

    /// Single-launch batched QSA `idx_tail` + PLE `conv` + PLE `token_hist` post-verify commit.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the qwen4_qsa_ple_commit_batch CUDA kernel signature"
    )]
    pub fn qsa_ple_commit_batch(
        &self,
        stream: &Arc<CudaStream>,
        qsa_ptrs: Option<&CudaSlice<u64>>,
        num_qsa: usize,
        qsa_tail_elems: usize,
        ple_ptrs: Option<&CudaSlice<u64>>,
        num_ple: usize,
        ple_conv_elems: usize,
        ple_hist_dev: Option<&CudaSlice<i64>>,
        slot: usize,
        slot_ptr: Option<&CudaSlice<i32>>,
    ) -> anyhow::Result<()> {
        let total_blocks = num_qsa + num_ple * 8;
        if total_blocks == 0 {
            return Ok(());
        }
        let qsa_ptr = qsa_ptrs.map_or(0u64, |p| p.device_ptr(stream).0);
        let ple_ptr = ple_ptrs.map_or(0u64, |p| p.device_ptr(stream).0);
        let ple_hist_ptr = ple_hist_dev.map_or(0u64, |p| p.device_ptr(stream).0);
        let slot_dev_ptr = slot_ptr.map_or(0u64, |p| p.device_ptr(stream).0);
        let num_qsa_i = i32::try_from(num_qsa)?;
        let qsa_elems_i = i32::try_from(qsa_tail_elems)?;
        let num_ple_i = i32::try_from(num_ple)?;
        let ple_elems_i = i32::try_from(ple_conv_elems)?;
        let slot_i = i32::try_from(slot)?;
        // SAFETY: pointer tables validated at construction against live QSA/PLE layer states.
        unsafe {
            stream
                .launch_builder(&self.qsa_ple_commit_batch)
                .arg(&qsa_ptr)
                .arg(&num_qsa_i)
                .arg(&qsa_elems_i)
                .arg(&ple_ptr)
                .arg(&num_ple_i)
                .arg(&ple_elems_i)
                .arg(&ple_hist_ptr)
                .arg(&slot_i)
                .arg(&slot_dev_ptr)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(total_blocks)?, 1, 1),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Packs `verify_tokens = [root_token, draft_ids[0..k]]` and sets `pos_dev[0] = start_pos`
    /// on GPU so DFlash 2 draft and target verify CUDA graphs execute back-to-back without
    /// a mid-round host synchronization.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the qwen4_pack_verify_tokens CUDA kernel signature"
    )]
    pub fn pack_verify_tokens(
        &self,
        stream: &Arc<CudaStream>,
        root_token: u32,
        draft_ids: &CudaSlice<i32>,
        verify_tokens: &mut CudaSlice<u32>,
        pos_dev: &mut CudaSlice<i32>,
        start_pos: usize,
        k: usize,
    ) -> anyhow::Result<()> {
        ensure!(k <= 31, "pack_verify_tokens supports k <= 31, got {k}");
        let start_pos_i = i32::try_from(start_pos)?;
        let k_i = i32::try_from(k)?;
        // SAFETY: `verify_tokens` has >= `k + 1` elements, `draft_ids` >= `k`, `pos_dev` >= 1.
        unsafe {
            stream
                .launch_builder(&self.pack_verify_tokens)
                .arg(&root_token)
                .arg(draft_ids)
                .arg(verify_tokens)
                .arg(pos_dev)
                .arg(&start_pos_i)
                .arg(&k_i)
                .launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (32, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Packs `verify_tokens = [root_token, *t1_ptr, tail_ids[0..tail_k]]` and sets
    /// `pos_dev[0] = start_pos` on GPU for zero-sync DMTP verify.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the qwen4_pack_dmtp_verify_tokens CUDA kernel signature"
    )]
    pub fn pack_dmtp_verify_tokens(
        &self,
        stream: &Arc<CudaStream>,
        root_token: u32,
        t1_ptr: &CudaSlice<u32>,
        tail_ids: &CudaSlice<i32>,
        verify_tokens: &mut CudaSlice<u32>,
        pos_dev: &mut CudaSlice<i32>,
        start_pos: usize,
        tail_k: usize,
    ) -> anyhow::Result<()> {
        ensure!(
            tail_k <= 30,
            "pack_dmtp_verify_tokens supports tail_k <= 30, got {tail_k}"
        );
        let start_pos_i = i32::try_from(start_pos)?;
        let tail_k_i = i32::try_from(tail_k)?;
        // SAFETY: buffer lengths cover `[0..2 + tail_k]` and `pos_dev[0]`.
        unsafe {
            stream
                .launch_builder(&self.pack_dmtp_verify_tokens)
                .arg(&root_token)
                .arg(t1_ptr)
                .arg(tail_ids)
                .arg(verify_tokens)
                .arg(pos_dev)
                .arg(&start_pos_i)
                .arg(&tail_k_i)
                .launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (32, 1, 1),
                    shared_mem_bytes: 0,
                })?;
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
        dst_q: &mut impl DeviceOut<u8>,
        dst_scale: &mut impl DeviceOut<f32>,
        rows: usize,
        k: usize,
    ) -> anyhow::Result<()> {
        let src = src.view();
        let mut dst_q = dst_q.view_mut();
        let mut dst_scale = dst_scale.view_mut();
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
                .arg(&mut dst_q)
                .arg(&mut dst_scale)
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

    /// Applies per-row input scales and per-column weight scales to an F32 GEMM buffer:
    /// `out[r, c] = bf16(raw[r, c] * x_scale[r] * w_scale[c])`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn scale_f32_to_bf16(
        &self,
        stream: &Arc<CudaStream>,
        raw: &impl DeviceIn<f32>,
        x_scale: &impl DeviceIn<f32>,
        w_scale: &impl DeviceIn<f32>,
        out: &mut impl DeviceOut<bf16>,
        m: usize,
        n: usize,
    ) -> anyhow::Result<()> {
        let raw = raw.view();
        let x_scale = x_scale.view();
        let w_scale = w_scale.view();
        let mut out = out.view_mut();
        ensure!(
            raw.len() >= m * n && x_scale.len() >= m && w_scale.len() >= n && out.len() >= m * n
        );
        let total = m * n;
        if total == 0 {
            return Ok(());
        }
        let m_i = i32::try_from(m)?;
        let n_i = i32::try_from(n)?;
        let grid = u32::try_from(total.div_ceil(BLOCK_256 as usize))?;
        // SAFETY: buffer lengths validated above.
        unsafe {
            stream
                .launch_builder(&self.scale_f32_to_bf16)
                .arg(&raw)
                .arg(&x_scale)
                .arg(&w_scale)
                .arg(&mut out)
                .arg(&m_i)
                .arg(&n_i)
                .launch(LaunchConfig {
                    grid_dim: (grid, 1, 1),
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
            (1..=8).contains(&rows),
            "gemv_fp8_rows requires 1..=8 rows, got {rows}"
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
        if vocab <= 256 {
            unsafe {
                stream
                    .launch_builder(&self.argmax_bf16_rows_small)
                    .arg(&logits)
                    .arg(&mut out_ids)
                    .arg(&rows_i)
                    .arg(&vocab_i)
                    .launch(LaunchConfig {
                        grid_dim: (u32::try_from(rows.div_ceil(8))?, 1, 1),
                        block_dim: (BLOCK_256, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
        } else {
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
        }
        Ok(())
    }

    /// PDL reduction of `[rows, stride]` (val, idx) partials from `LinearRows::run_argmax` into
    /// `out_ids[rows]`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn argmax_partials(
        &self,
        stream: &Arc<CudaStream>,
        vals: &impl DeviceIn<f32>,
        idxs: &impl DeviceIn<i32>,
        out_ids: &mut impl DeviceOut<u32>,
        rows: usize,
        count: usize,
        stride: usize,
    ) -> anyhow::Result<()> {
        self.laminar.launch_qwen4_argmax_partials(
            stream,
            (u32::try_from(rows)?, 1, 1),
            vals,
            idxs,
            out_ids,
            i32::try_from(rows)?,
            i32::try_from(count)?,
            i32::try_from(stride)?,
        )
    }

    /// Quantizes BF16 routed experts `[experts, rows_per_expert, k]` into ModelOpt Four-Over-Six
    /// NVFP4 (`dst_w[experts, rows, k/2]`, `dst_s[experts, rows, k/16]`, `dst_s2[experts]`).
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn quantize_nvfp4_experts(
        &self,
        stream: &Arc<CudaStream>,
        src: &impl DeviceIn<bf16>,
        dst_w: &mut impl DeviceOut<u8>,
        dst_s: &mut impl DeviceOut<u8>,
        dst_s2: &mut impl DeviceOut<f32>,
        experts: usize,
        rows_per_expert: usize,
        k: usize,
    ) -> anyhow::Result<()> {
        ensure!(
            k.is_multiple_of(16),
            "quantize_nvfp4_experts k={k} must be a multiple of 16"
        );
        let src = src.view();
        let mut dst_w = dst_w.view_mut();
        let mut dst_s = dst_s.view_mut();
        let mut dst_s2 = dst_s2.view_mut();
        let e_i = i32::try_from(experts)?;
        let r_i = i32::try_from(rows_per_expert)?;
        let k_i = i32::try_from(k)?;
        let mut b = stream.launch_builder(&self.quantize_nvfp4_experts);
        b.arg(&src)
            .arg(&mut dst_w)
            .arg(&mut dst_s)
            .arg(&mut dst_s2)
            .arg(&e_i)
            .arg(&r_i)
            .arg(&k_i);
        // SAFETY: callers size all output buffers for `[experts, rows_per_expert, k]`.
        unsafe {
            b.launch(LaunchConfig {
                grid_dim: (u32::try_from(experts)?, 1, 1),
                block_dim: (BLOCK_256, 1, 1),
                shared_mem_bytes: 0,
            })?;
        }
        Ok(())
    }

    /// Quantizes BF16 rows `[rows, k]` (`k % 16 == 0`) into per-row Four-Over-Six NVFP4.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn quantize_nvfp4_rows_bf16(
        &self,
        stream: &Arc<CudaStream>,
        src: &impl DeviceIn<bf16>,
        dst_w: &mut impl DeviceOut<u8>,
        dst_s: &mut impl DeviceOut<u8>,
        dst_s2: &mut impl DeviceOut<f32>,
        rows: usize,
        k: usize,
    ) -> anyhow::Result<()> {
        ensure!(
            k.is_multiple_of(16),
            "quantize_nvfp4_rows_bf16 k={k} must be a multiple of 16"
        );
        let src = src.view();
        let mut dst_w = dst_w.view_mut();
        let mut dst_s = dst_s.view_mut();
        let mut dst_s2 = dst_s2.view_mut();
        let r_i = i32::try_from(rows)?;
        let k_i = i32::try_from(k)?;
        let mut b = stream.launch_builder(&self.quantize_nvfp4_rows_bf16);
        b.arg(&src)
            .arg(&mut dst_w)
            .arg(&mut dst_s)
            .arg(&mut dst_s2)
            .arg(&r_i)
            .arg(&k_i);
        // SAFETY: callers size all output buffers for `[rows, k]`.
        unsafe {
            b.launch(LaunchConfig {
                grid_dim: (u32::try_from(rows.div_ceil(4))?, 1, 1),
                block_dim: (BLOCK_128, 1, 1),
                shared_mem_bytes: 0,
            })?;
        }
        Ok(())
    }

    /// Quantizes per-row FP8-E4M3 rows `[rows, k]` (`k % 16 == 0`) into per-row Four-Over-Six NVFP4.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn quantize_nvfp4_rows_fp8(
        &self,
        stream: &Arc<CudaStream>,
        src_q: &impl DeviceIn<u8>,
        src_s: &impl DeviceIn<f32>,
        dst_w: &mut impl DeviceOut<u8>,
        dst_s: &mut impl DeviceOut<u8>,
        dst_s2: &mut impl DeviceOut<f32>,
        rows: usize,
        k: usize,
    ) -> anyhow::Result<()> {
        ensure!(
            k.is_multiple_of(16),
            "quantize_nvfp4_rows_fp8 k={k} must be a multiple of 16"
        );
        let src_q = src_q.view();
        let src_s = src_s.view();
        let mut dst_w = dst_w.view_mut();
        let mut dst_s = dst_s.view_mut();
        let mut dst_s2 = dst_s2.view_mut();
        let r_i = i32::try_from(rows)?;
        let k_i = i32::try_from(k)?;
        let mut b = stream.launch_builder(&self.quantize_nvfp4_rows_fp8);
        b.arg(&src_q)
            .arg(&src_s)
            .arg(&mut dst_w)
            .arg(&mut dst_s)
            .arg(&mut dst_s2)
            .arg(&r_i)
            .arg(&k_i);
        // SAFETY: callers size all output buffers for `[rows, k]`.
        unsafe {
            b.launch(LaunchConfig {
                grid_dim: (u32::try_from(rows.div_ceil(4))?, 1, 1),
                block_dim: (BLOCK_128, 1, 1),
                shared_mem_bytes: 0,
            })?;
        }
        Ok(())
    }

    /// Fused PDL 1-row NVFP4 draft LM head (`K = 2048`) + exact full-vocab argmax and top-1
    /// softmax probability (`out_conf[0]`).
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the two PDL CUDA kernel signatures"
    )]
    pub fn lm_head_nvfp4_argmax_1row_conf(
        &self,
        stream: &Arc<CudaStream>,
        w: &CudaSlice<u8>,
        s: &CudaSlice<u8>,
        s2: &CudaSlice<f32>,
        x: &impl DeviceIn<bf16>,
        partial_vals: &mut CudaSlice<f32>,
        partial_idxs: &mut CudaSlice<i32>,
        partial_vals2: &mut CudaSlice<f32>,
        partial_idxs2: &mut CudaSlice<i32>,
        partial_sum_exp: &mut CudaSlice<f32>,
        out_id: &mut impl DeviceOut<u32>,
        out_conf: &mut CudaSlice<f32>,
        out_meta: &mut CudaSlice<u32>,
        vocab: usize,
        shortlist: Option<(usize, usize)>,
    ) -> anyhow::Result<()> {
        let (head_limit, tail_start) = match shortlist {
            Some((h_lim, t_start)) if h_lim < vocab && t_start <= vocab && h_lim <= t_start => {
                (h_lim, t_start)
            }
            _ => (vocab, vocab),
        };
        let tiles = head_limit.div_ceil(16) + (vocab - tail_start).div_ceil(16);
        let x = x.view();
        let mut out_id = out_id.view_mut();
        ensure!(x.len() >= 2048, "lm_head_nvfp4_argmax_1row requires K=2048");
        ensure!(
            partial_vals.len() >= tiles
                && partial_idxs.len() >= tiles
                && partial_vals2.len() >= tiles
                && partial_idxs2.len() >= tiles
                && partial_sum_exp.len() >= tiles
                && out_meta.len() >= 4
        );

        self.laminar.launch_qwen4_lm_head_nvfp4_argmax_1row(
            stream,
            (u32::try_from(tiles)?, 1, 1),
            w,
            s,
            s2,
            &x,
            partial_vals,
            partial_idxs,
            partial_vals2,
            partial_idxs2,
            partial_sum_exp,
            i32::try_from(vocab)?,
            i32::try_from(head_limit)?,
            i32::try_from(tail_start)?,
        )?;

        let mut red_args = KernelArgs::default();
        red_args
            .ptr(&*partial_vals, stream)
            .ptr(&*partial_idxs, stream)
            .ptr(&*partial_vals2, stream)
            .ptr(&*partial_idxs2, stream)
            .ptr(&*partial_sum_exp, stream)
            .ptr_mut(&mut out_id, stream)
            .ptr_mut(out_conf, stream)
            .ptr_mut(out_meta, stream)
            .i32(i32::try_from(tiles)?);
        let red_cfg = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: partials hold `tiles` elements written by the preceding PDL kernel.
        unsafe {
            red_args.launch_pdl(stream, &self.argmax_partials_conf, red_cfg)?;
        }
        Ok(())
    }

    /// Fused PDL 1-row NVFP4 draft LM head (`K = 2048`) + single-CTA coupled Gumbel-max
    /// sampler (`temperature`, `top_k`, `top_p`, `min_p`, `seed`, `sample_pos_dev[0]`).
    ///
    /// Supports either a static two-range shortlist (`shortlist = Some((head_limit, tail_start))`)
    /// or full vocabulary (`shortlist = None`), or an optional dynamic candidate ID buffer
    /// (`cand_ids = Some((buf, count))`) for clustered draft heads (FlashHead).
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the two PDL CUDA kernel signatures for fused sampled LM head"
    )]
    pub fn lm_head_nvfp4_sample_1row(
        &self,
        stream: &Arc<CudaStream>,
        w: &CudaSlice<u8>,
        s: &CudaSlice<u8>,
        s2: &CudaSlice<f32>,
        x: &impl DeviceIn<bf16>,
        cand_ids: Option<(&CudaSlice<i32>, usize)>,
        compact_logits: &mut CudaSlice<bf16>,
        partial_vals: &mut CudaSlice<f32>,
        race_cfg: &CudaSlice<u32>,
        sample_pos_dev: &CudaSlice<i32>,
        out_id: &mut impl DeviceOut<u32>,
        out_conf: &mut CudaSlice<f32>,
        vocab: usize,
        shortlist: Option<(usize, usize)>,
    ) -> anyhow::Result<()> {
        let (head_limit, tail_start, cand_count, tiles) = if let Some((buf, count)) = cand_ids {
            ensure!(count > 0 && buf.len() >= count, "invalid cand_ids buffer");
            (vocab, vocab, count, count.div_ceil(16))
        } else {
            let (h_lim, t_start) = match shortlist {
                Some((h_lim, t_start)) if h_lim < vocab && t_start <= vocab && h_lim <= t_start => {
                    (h_lim, t_start)
                }
                _ => (vocab, vocab),
            };
            let tiles = h_lim.div_ceil(16) + (vocab - t_start).div_ceil(16);
            (h_lim, t_start, 0, tiles)
        };
        let x = x.view();
        let mut out_id = out_id.view_mut();
        ensure!(x.len() >= 2048, "lm_head_nvfp4_sample_1row requires K=2048");
        ensure!(
            compact_logits.len() >= tiles * 16 && partial_vals.len() >= tiles,
            "compact_logits ({}) / partial_vals ({}) too small for {tiles} tiles",
            compact_logits.len(),
            partial_vals.len()
        );
        ensure!(race_cfg.len() >= 8, "race_cfg requires 8 u32 words");

        let mut head_args = KernelArgs::default();
        head_args
            .ptr(w, stream)
            .ptr(s, stream)
            .ptr(s2, stream)
            .ptr(&x, stream)
            .ptr_mut(&mut *compact_logits, stream)
            .ptr_mut(&mut *partial_vals, stream)
            .i32(i32::try_from(vocab)?)
            .i32(i32::try_from(head_limit)?)
            .i32(i32::try_from(tail_start)?);
        let head_cfg = LaunchConfig {
            grid_dim: (u32::try_from(tiles)?, 1, 1),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: only read-only weights `(w, s, s2)` are preloaded before `pdl_wait()`.
        unsafe {
            head_args.launch_pdl(stream, &self.lm_head_nvfp4_logits_1row, head_cfg)?;
        }

        let mut samp_args = KernelArgs::default();
        samp_args
            .ptr(&*compact_logits, stream)
            .ptr(&*partial_vals, stream);
        if let Some((buf, _)) = cand_ids {
            samp_args.ptr(buf, stream);
        } else {
            samp_args.u64(0);
        }
        samp_args
            .ptr(race_cfg, stream)
            .ptr(sample_pos_dev, stream)
            .ptr_mut(&mut out_id, stream)
            .ptr_mut(out_conf, stream)
            .i32(i32::try_from(tiles)?)
            .i32(i32::try_from(vocab)?)
            .i32(i32::try_from(head_limit)?)
            .i32(i32::try_from(tail_start)?)
            .i32(i32::try_from(cand_count)?);
        let samp_cfg = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (512, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: `qwen4_sample_compact_1row` executes `pdl_wait()` before all global loads.
        unsafe {
            samp_args.launch_pdl(stream, &self.sample_compact_1row, samp_cfg)?;
        }
        Ok(())
    }

    /// Dequantizes NVFP4 `[rows, 2048]` rows into unit-L2-normalized BF16 rows on GPU.
    pub fn dequant_nvfp4_unit_rows(
        &self,
        stream: &Arc<CudaStream>,
        w: &CudaSlice<u8>,
        s: &CudaSlice<u8>,
        s2: &CudaSlice<f32>,
        out_unit: &mut CudaSlice<bf16>,
        rows: usize,
    ) -> anyhow::Result<()> {
        ensure!(out_unit.len() >= rows * 2048);
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(rows)?, 1, 1),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        let rows_i32 = i32::try_from(rows)?;
        let mut launch = stream.launch_builder(&self.dequant_nvfp4_unit_rows);
        launch.arg(w).arg(s).arg(s2).arg(out_unit).arg(&rows_i32);
        // SAFETY: buffer sizes validated for `[rows, 2048]`.
        unsafe {
            launch.launch(cfg)?;
        }
        Ok(())
    }

    /// L2-normalizes BF16 `[rows, 2048]` rows into unit-norm BF16 rows on GPU.
    pub fn unit_norm_bf16_rows(
        &self,
        stream: &Arc<CudaStream>,
        src: &CudaSlice<bf16>,
        out_unit: &mut CudaSlice<bf16>,
        rows: usize,
    ) -> anyhow::Result<()> {
        ensure!(src.len() >= rows * 2048 && out_unit.len() >= rows * 2048);
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(rows)?, 1, 1),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        let rows_i32 = i32::try_from(rows)?;
        let mut launch = stream.launch_builder(&self.unit_norm_bf16_rows);
        launch.arg(src).arg(out_unit).arg(&rows_i32);
        // SAFETY: buffer sizes validated for `[rows, 2048]`.
        unsafe {
            launch.launch(cfg)?;
        }
        Ok(())
    }

    /// Gathers `n` BF16 rows of width 2048 from `src` by `row_ids[0..n)`.
    pub fn gather_bf16_rows(
        &self,
        stream: &Arc<CudaStream>,
        src: &CudaSlice<bf16>,
        row_ids: &impl DeviceIn<u32>,
        dst: &mut impl DeviceOut<bf16>,
        n: usize,
    ) -> anyhow::Result<()> {
        let row_ids = row_ids.view();
        let mut dst = dst.view_mut();
        ensure!(row_ids.len() >= n && dst.len() >= n * 2048);
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(n)?, 1, 1),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        let n_i32 = i32::try_from(n)?;
        let mut launch = stream.launch_builder(&self.gather_bf16_rows);
        launch.arg(src).arg(&row_ids).arg(&mut dst).arg(&n_i32);
        // SAFETY: buffer sizes validated.
        unsafe {
            launch.launch(cfg)?;
        }
        Ok(())
    }

    /// Accumulates BF16 `[n, 2048]` rows into F32 `centroids_f32[k, 2048]` and normalizes into
    /// unit BF16 `centroids_bf16[k, 2048]` on GPU.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors spherical K-means accumulate + normalize kernel arguments"
    )]
    pub fn flashhead_update_centroids(
        &self,
        stream: &Arc<CudaStream>,
        rows: &impl DeviceIn<bf16>,
        assign: &impl DeviceIn<u32>,
        centroids_f32: &mut impl DeviceOut<f32>,
        counts: &mut impl DeviceOut<u32>,
        centroids_bf16: &mut impl DeviceOut<bf16>,
        n: usize,
        k: usize,
    ) -> anyhow::Result<()> {
        let rows = rows.view();
        let assign = assign.view();
        let mut centroids_f32 = centroids_f32.view_mut();
        let mut counts = counts.view_mut();
        let mut centroids_bf16 = centroids_bf16.view_mut();
        ensure!(
            rows.len() >= n * 2048
                && assign.len() >= n
                && centroids_f32.len() >= k * 2048
                && counts.len() >= k
                && centroids_bf16.len() >= k * 2048
        );
        let n_i32 = i32::try_from(n)?;
        let k_i32 = i32::try_from(k)?;
        if k <= 64 {
            let max_splits = (2048 / k.max(1)).clamp(1, 64);
            let splits = n.div_ceil(32).clamp(1, max_splits);
            if splits > 1 {
                stream.memset_zeros(&mut centroids_f32)?;
                stream.memset_zeros(&mut counts)?;
            }
            let acc_cfg = LaunchConfig {
                grid_dim: (u32::try_from(k)?, u32::try_from(splits)?, 1),
                block_dim: (BLOCK_256, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut acc_launch = stream.launch_builder(&self.flashhead_accum_centroids_smallk);
            acc_launch
                .arg(&rows)
                .arg(&assign)
                .arg(&mut centroids_f32)
                .arg(&mut counts)
                .arg(&n_i32)
                .arg(&k_i32);
            // SAFETY: validated buffer sizes; overwrites or atomically sums into `[k, 2048]` and `counts[0..k)`.
            unsafe {
                acc_launch.launch(acc_cfg)?;
            }
        } else {
            stream.memset_zeros(&mut centroids_f32)?;
            stream.memset_zeros(&mut counts)?;
            let acc_cfg = LaunchConfig {
                grid_dim: (u32::try_from(n.min(2048))?, 1, 1),
                block_dim: (BLOCK_256, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut acc_launch = stream.launch_builder(&self.flashhead_accum_centroids);
            acc_launch
                .arg(&rows)
                .arg(&assign)
                .arg(&mut centroids_f32)
                .arg(&mut counts)
                .arg(&n_i32)
                .arg(&k_i32);
            // SAFETY: validated buffer sizes.
            unsafe {
                acc_launch.launch(acc_cfg)?;
            }
        }
        let norm_cfg = LaunchConfig {
            grid_dim: (u32::try_from(k)?, 1, 1),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        let c_f32_ro = centroids_f32.as_view();
        let cnt_ro = counts.as_view();
        let mut norm_launch = stream.launch_builder(&self.flashhead_norm_centroids);
        norm_launch
            .arg(&c_f32_ro)
            .arg(&cnt_ro)
            .arg(&rows)
            .arg(&mut centroids_bf16)
            .arg(&k_i32)
            .arg(&n_i32);
        // SAFETY: validated buffer sizes.
        unsafe {
            norm_launch.launch(norm_cfg)?;
        }
        Ok(())
    }

    /// FlashHead PDL 1-row NVFP4 greedy argmax + confidence over `budget_tiles` top-scored
    /// semantic clusters (`centroids_fp8` GEMV -> `flashhead_pick_tiles` ->
    /// `lm_head_nvfp4_flashhead_argmax_1row` -> `argmax_partials_conf`).
    #[expect(
        clippy::too_many_arguments,
        reason = "chains centroid scoring, tile selection, NVFP4 FlashHead GEMV, and partial reduce"
    )]
    pub fn lm_head_nvfp4_flashhead_argmax_1row_conf(
        &self,
        stream: &Arc<CudaStream>,
        centroids_q: &CudaSlice<u8>,
        centroids_s: &CudaSlice<f32>,
        cluster_tile_start: &CudaSlice<i32>,
        cluster_tile_count: &CudaSlice<i32>,
        vocab_id_perm: &CudaSlice<i32>,
        centroid_scores: &mut CudaSlice<bf16>,
        active_tiles: &mut CudaSlice<i32>,
        w: &CudaSlice<u8>,
        s: &CudaSlice<u8>,
        s2: &CudaSlice<f32>,
        x: &impl DeviceIn<bf16>,
        partial_vals: &mut CudaSlice<f32>,
        partial_idxs: &mut CudaSlice<i32>,
        partial_vals2: &mut CudaSlice<f32>,
        partial_idxs2: &mut CudaSlice<i32>,
        partial_sum_exp: &mut CudaSlice<f32>,
        out_id: &mut impl DeviceOut<u32>,
        out_conf: &mut CudaSlice<f32>,
        out_meta: &mut CudaSlice<u32>,
        num_clusters: usize,
        budget_tiles: usize,
        vocab: usize,
    ) -> anyhow::Result<()> {
        let x = x.view();
        let mut out_id = out_id.view_mut();
        ensure!(
            num_clusters > 0 && num_clusters <= 2048,
            "FlashHead supports 1..=2048 clusters, got {num_clusters}"
        );
        ensure!(
            x.len() >= 2048
                && centroid_scores.len() >= num_clusters
                && active_tiles.len() >= budget_tiles
                && partial_vals.len() >= budget_tiles
                && partial_idxs.len() >= budget_tiles
                && partial_vals2.len() >= budget_tiles
                && partial_idxs2.len() >= budget_tiles
                && partial_sum_exp.len() >= budget_tiles
                && out_meta.len() >= 4
        );

        // 1. Score all `num_clusters` centroids (`[C, 2048]` FP8, ~2.3 MiB L2-resident).
        self.gemv_fp8(
            stream,
            centroids_q,
            centroids_s,
            &x,
            &mut centroid_scores.slice_mut(..num_clusters),
            num_clusters,
            2048,
        )?;

        // 2. Single-CTA PDL bitonic sort + tile-budget fill into `active_tiles[0..budget_tiles)`.
        let mut pick_args = KernelArgs::default();
        pick_args
            .ptr(&*centroid_scores, stream)
            .ptr(cluster_tile_start, stream)
            .ptr(cluster_tile_count, stream)
            .ptr_mut(&mut *active_tiles, stream)
            .i32(i32::try_from(num_clusters)?)
            .i32(i32::try_from(budget_tiles)?);
        let pick_cfg = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: `qwen4_flashhead_pick_tiles` waits on PDL before all global loads.
        unsafe {
            pick_args.launch_pdl(stream, &self.flashhead_pick_tiles, pick_cfg)?;
        }

        // 3. Coalesced 16-row NVFP4 GEMV over `active_tiles[0..budget_tiles)`.
        let mut head_args = KernelArgs::default();
        head_args
            .ptr(w, stream)
            .ptr(s, stream)
            .ptr(s2, stream)
            .ptr(&x, stream)
            .ptr(&*active_tiles, stream)
            .ptr(vocab_id_perm, stream)
            .ptr_mut(&mut *partial_vals, stream)
            .ptr_mut(&mut *partial_idxs, stream)
            .ptr_mut(&mut *partial_vals2, stream)
            .ptr_mut(&mut *partial_idxs2, stream)
            .ptr_mut(&mut *partial_sum_exp, stream)
            .i32(i32::try_from(vocab)?);
        let head_cfg = LaunchConfig {
            grid_dim: (u32::try_from(budget_tiles)?, 1, 1),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: `qwen4_lm_head_nvfp4_flashhead_argmax_1row` waits on PDL before all loads.
        unsafe {
            head_args.launch_pdl(stream, &self.lm_head_nvfp4_flashhead_argmax_1row, head_cfg)?;
        }

        // 4. Reduce `budget_tiles` partials into top-1 & top-2 `(id, conf)` + 16-byte packed meta.
        let mut red_args = KernelArgs::default();
        red_args
            .ptr(&*partial_vals, stream)
            .ptr(&*partial_idxs, stream)
            .ptr(&*partial_vals2, stream)
            .ptr(&*partial_idxs2, stream)
            .ptr(&*partial_sum_exp, stream)
            .ptr_mut(&mut out_id, stream)
            .ptr_mut(out_conf, stream)
            .ptr_mut(out_meta, stream)
            .i32(i32::try_from(budget_tiles)?);
        let red_cfg = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: partials hold `budget_tiles` elements written by step 3.
        unsafe {
            red_args.launch_pdl(stream, &self.argmax_partials_conf, red_cfg)?;
        }
        Ok(())
    }

    /// FlashHead PDL 1-row NVFP4 coupled Gumbel-max sampler over `budget_tiles` top-scored
    /// semantic clusters (`centroids_fp8` GEMV -> `flashhead_pick_tiles` ->
    /// `lm_head_nvfp4_flashhead_logits_1row` -> `sample_compact_1row`).
    #[expect(
        clippy::too_many_arguments,
        reason = "chains centroid scoring, tile selection, NVFP4 FlashHead GEMV, and compact sampler"
    )]
    pub fn lm_head_nvfp4_flashhead_sample_1row(
        &self,
        stream: &Arc<CudaStream>,
        centroids_q: &CudaSlice<u8>,
        centroids_s: &CudaSlice<f32>,
        cluster_tile_start: &CudaSlice<i32>,
        cluster_tile_count: &CudaSlice<i32>,
        vocab_id_perm: &CudaSlice<i32>,
        centroid_scores: &mut CudaSlice<bf16>,
        active_tiles: &mut CudaSlice<i32>,
        cand_ids: &mut CudaSlice<i32>,
        w: &CudaSlice<u8>,
        s: &CudaSlice<u8>,
        s2: &CudaSlice<f32>,
        x: &impl DeviceIn<bf16>,
        compact_logits: &mut CudaSlice<bf16>,
        partial_vals: &mut CudaSlice<f32>,
        race_cfg: &CudaSlice<u32>,
        sample_pos_dev: &CudaSlice<i32>,
        out_id: &mut impl DeviceOut<u32>,
        out_conf: &mut CudaSlice<f32>,
        num_clusters: usize,
        budget_tiles: usize,
        vocab: usize,
    ) -> anyhow::Result<()> {
        let x = x.view();
        let mut out_id = out_id.view_mut();
        let cand_count = budget_tiles * 16;
        ensure!(
            num_clusters > 0 && num_clusters <= 2048,
            "FlashHead supports 1..=2048 clusters, got {num_clusters}"
        );
        ensure!(
            x.len() >= 2048
                && centroid_scores.len() >= num_clusters
                && active_tiles.len() >= budget_tiles
                && cand_ids.len() >= cand_count
                && compact_logits.len() >= cand_count
                && partial_vals.len() >= budget_tiles
                && race_cfg.len() >= 8
        );

        self.gemv_fp8(
            stream,
            centroids_q,
            centroids_s,
            &x,
            &mut centroid_scores.slice_mut(..num_clusters),
            num_clusters,
            2048,
        )?;

        let mut pick_args = KernelArgs::default();
        pick_args
            .ptr(&*centroid_scores, stream)
            .ptr(cluster_tile_start, stream)
            .ptr(cluster_tile_count, stream)
            .ptr_mut(&mut *active_tiles, stream)
            .i32(i32::try_from(num_clusters)?)
            .i32(i32::try_from(budget_tiles)?);
        let pick_cfg = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: `qwen4_flashhead_pick_tiles` waits on PDL before all global loads.
        unsafe {
            pick_args.launch_pdl(stream, &self.flashhead_pick_tiles, pick_cfg)?;
        }

        let mut head_args = KernelArgs::default();
        head_args
            .ptr(w, stream)
            .ptr(s, stream)
            .ptr(s2, stream)
            .ptr(&x, stream)
            .ptr(&*active_tiles, stream)
            .ptr(vocab_id_perm, stream)
            .ptr_mut(&mut *compact_logits, stream)
            .ptr_mut(&mut *cand_ids, stream)
            .ptr_mut(&mut *partial_vals, stream)
            .i32(i32::try_from(vocab)?);
        let head_cfg = LaunchConfig {
            grid_dim: (u32::try_from(budget_tiles)?, 1, 1),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: `qwen4_lm_head_nvfp4_flashhead_logits_1row` waits on PDL before all loads.
        unsafe {
            head_args.launch_pdl(stream, &self.lm_head_nvfp4_flashhead_logits_1row, head_cfg)?;
        }

        let mut samp_args = KernelArgs::default();
        samp_args
            .ptr(&*compact_logits, stream)
            .ptr(&*partial_vals, stream)
            .ptr(&*cand_ids, stream)
            .ptr(race_cfg, stream)
            .ptr(sample_pos_dev, stream)
            .ptr_mut(&mut out_id, stream)
            .ptr_mut(out_conf, stream)
            .i32(i32::try_from(budget_tiles)?)
            .i32(i32::try_from(vocab)?)
            .i32(i32::try_from(vocab)?)
            .i32(i32::try_from(vocab)?)
            .i32(i32::try_from(cand_count)?);
        let samp_cfg = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (512, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: `qwen4_sample_compact_1row` waits on PDL before all global loads.
        unsafe {
            samp_args.launch_pdl(stream, &self.sample_compact_1row, samp_cfg)?;
        }
        Ok(())
    }

    /// Fused PDL 1-row NVFP4 target LM head (`K = 2048`) + full-vocab greedy argmax (skips
    /// `sum_exp` computation).
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the two PDL CUDA kernel signatures"
    )]
    pub fn lm_head_nvfp4_argmax_1row(
        &self,
        stream: &Arc<CudaStream>,
        w: &CudaSlice<u8>,
        s: &CudaSlice<u8>,
        s2: &CudaSlice<f32>,
        x: &impl DeviceIn<bf16>,
        partial_vals: &mut CudaSlice<f32>,
        partial_idxs: &mut CudaSlice<i32>,
        out_id: &mut impl DeviceOut<u32>,
        vocab: usize,
    ) -> anyhow::Result<()> {
        let tiles = vocab.div_ceil(16);
        let x = x.view();
        ensure!(x.len() >= 2048, "lm_head_nvfp4_argmax_1row requires K=2048");
        ensure!(partial_vals.len() >= tiles && partial_idxs.len() >= tiles);

        let null_ptr = 0u64;
        let vocab_i = i32::try_from(vocab)?;
        let mut head_args = KernelArgs::default();
        head_args
            .ptr(w, stream)
            .ptr(s, stream)
            .ptr(s2, stream)
            .ptr(&x, stream)
            .ptr_mut(&mut *partial_vals, stream)
            .ptr_mut(&mut *partial_idxs, stream)
            .u64(null_ptr)
            .u64(null_ptr)
            .u64(null_ptr)
            .i32(vocab_i)
            .i32(vocab_i)
            .i32(vocab_i);
        let head_cfg = LaunchConfig {
            grid_dim: (u32::try_from(tiles)?, 1, 1),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: only read-only weights `(w, s, s2)` are preloaded before `pdl_wait()`.
        unsafe {
            head_args.launch_pdl(
                stream,
                &self.laminar.qwen4_lm_head_nvfp4_argmax_1row,
                head_cfg,
            )?;
        }
        self.argmax_partials(stream, partial_vals, partial_idxs, out_id, 1, tiles, tiles)
    }

    /// Fused PDL multi-row (`rows = 1..=16`) NVFP4 target LM head (`K = 2048`) + full-vocab
    /// greedy argmax without materializing `[rows, vocab]` BF16 logits in DRAM.
    ///
    /// Uses the exact same `dot16_e2m1_bf16` math as [`Self::lm_head_nvfp4_argmax_1row`],
    /// guaranteeing bit-exact `rows == 1` vs `rows == 2..=16` parity.
    ///
    /// # Errors
    ///
    /// Returns an error if `rows` is outside `1..=16`, buffer lengths are insufficient, or the
    /// CUDA kernel launch fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the two PDL CUDA kernel signatures"
    )]
    pub fn lm_head_nvfp4_argmax_rows(
        &self,
        stream: &Arc<CudaStream>,
        w: &CudaSlice<u8>,
        s: &CudaSlice<u8>,
        s2: &CudaSlice<f32>,
        x: &impl DeviceIn<bf16>,
        partial_vals: &mut CudaSlice<f32>,
        partial_idxs: &mut CudaSlice<i32>,
        out_ids: &mut impl DeviceOut<u32>,
        rows: usize,
        vocab: usize,
    ) -> anyhow::Result<()> {
        ensure!(
            (1..=64).contains(&rows),
            "lm_head_nvfp4_argmax_rows requires rows in 1..=64, got {rows}"
        );
        let cta_tiles = vocab.div_ceil(128);
        let x = x.view();
        ensure!(
            x.len() >= rows * 2048,
            "lm_head_nvfp4_argmax_rows requires K=2048 for {rows} rows"
        );
        ensure!(
            partial_vals.len() >= rows * cta_tiles && partial_idxs.len() >= rows * cta_tiles,
            "lm_head_nvfp4_argmax_rows partials too small for {rows} x {cta_tiles}"
        );

        let grid_dim = (u32::try_from(cta_tiles)?, 1, 1);
        let rows_i = i32::try_from(rows)?;
        let vocab_i = i32::try_from(vocab)?;
        if rows <= 8 {
            self.laminar.launch_qwen4_lm_head_nvfp4_argmax_rows(
                stream,
                grid_dim,
                w,
                s,
                s2,
                &x,
                partial_vals,
                partial_idxs,
                rows_i,
                vocab_i,
            )?;
        } else if rows <= 16 {
            self.laminar.launch_qwen4_lm_head_nvfp4_argmax_rows16(
                stream,
                grid_dim,
                w,
                s,
                s2,
                &x,
                partial_vals,
                partial_idxs,
                rows_i,
                vocab_i,
            )?;
        } else if rows <= 32 {
            self.laminar.launch_qwen4_lm_head_nvfp4_argmax_rows32(
                stream,
                grid_dim,
                w,
                s,
                s2,
                &x,
                partial_vals,
                partial_idxs,
                rows_i,
                vocab_i,
            )?;
        } else {
            self.laminar.launch_qwen4_lm_head_nvfp4_argmax_rows64(
                stream,
                grid_dim,
                w,
                s,
                s2,
                &x,
                partial_vals,
                partial_idxs,
                rows_i,
                vocab_i,
            )?;
        }
        self.argmax_partials(
            stream,
            partial_vals,
            partial_idxs,
            out_ids,
            rows,
            cta_tiles,
            cta_tiles,
        )
    }

    /// Multi-row NVFP4 LM head (`K = 2048`) producing BF16 logits `[rows, vocab]`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn lm_head_nvfp4_rows(
        &self,
        stream: &Arc<CudaStream>,
        weight: &CudaSlice<u8>,
        scales: &CudaSlice<u8>,
        s2: &CudaSlice<f32>,
        input: &impl DeviceIn<bf16>,
        out: &mut impl DeviceOut<bf16>,
        rows: usize,
        vocab: usize,
        k: usize,
    ) -> anyhow::Result<()> {
        ensure!(k == 2048, "lm_head_nvfp4_rows requires K=2048, got {k}");
        if rows == 0 || vocab == 0 {
            return Ok(());
        }
        let input = input.view();
        let mut out = out.view_mut();
        let rows_i = i32::try_from(rows)?;
        let vocab_i = i32::try_from(vocab)?;
        let mut args = KernelArgs::default();
        args.ptr(weight, stream)
            .ptr(scales, stream)
            .ptr(s2, stream)
            .ptr(&input, stream)
            .ptr_mut(&mut out, stream)
            .i32(rows_i)
            .i32(vocab_i);
        let cfg = LaunchConfig {
            grid_dim: (
                u32::try_from(vocab.div_ceil(128))?,
                u32::try_from(rows.div_ceil(8))?,
                1,
            ),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: callers size `input` for `[rows, 2048]` and `out` for `[rows, vocab]`;
        // only read-only weights `(weight, scales, s2)` are preloaded before `pdl_wait()`.
        unsafe {
            args.launch_pdl(stream, &self.lm_head_nvfp4_rows, cfg)?;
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
                .launch_builder(&self.ple_gather_fp8)
                .arg(&ple_table)
                .arg(&ple_weight_scale)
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
        branch_parent_ptr: Option<&CudaSlice<i32>>,
        rows: usize,
        channels: usize,
    ) -> anyhow::Result<()> {
        let mut hidden_states = hidden_states.view_mut();
        let gated_value = gated_value.view();
        let x_normed = x_normed.view();
        let rows_i = i32::try_from(rows)?;
        let ch_i = i32::try_from(channels)?;
        let bp_addr = branch_parent_ptr.map_or(0u64, |b| b.device_ptr(stream).0);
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
                .arg(&bp_addr)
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
        branch_parent_ptr: Option<&CudaSlice<i32>>,
        rows: usize,
        channels: usize,
    ) -> anyhow::Result<()> {
        let x = x.view();
        let mut out = out.view_mut();
        let rows_i = i32::try_from(rows)?;
        let ch_i = i32::try_from(channels)?;
        let mut args = KernelArgs::default();
        args.ptr(&x, stream)
            .ptr(weight, stream)
            .ptr(conv_in, stream)
            .ptr_mut(conv_hist, stream)
            .ptr_mut(&mut out, stream);
        if let Some(bp) = branch_parent_ptr {
            args.ptr(bp, stream);
        } else {
            args.u64(0u64);
        }
        args.i32(rows_i).i32(ch_i);
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(channels.div_ceil(BLOCK_256 as usize))?, 1, 1),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: buffer shapes validated by model allocation; only read-only `weight` is preloaded before `pdl_wait()`.
        unsafe {
            args.launch_pdl(stream, &self.gdn_conv1d_silu_verify, cfg)?;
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
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Zero-snapshot read-only verify variant of GDN recurrence: runs all `rows` steps in
    /// registers without mutating `state_in` and records only `(k, v, decay, beta)` for
    /// [`Self::gdn_commit_replay`].
    ///
    /// # Errors
    ///
    /// Returns an error if shapes are invalid or the CUDA launch fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn gdn_recurrence_verify_record(
        &self,
        stream: &Arc<CudaStream>,
        conv_qkv: &impl DeviceIn<bf16>,
        b_in: &impl DeviceIn<bf16>,
        a_in: &impl DeviceIn<bf16>,
        a_log: &CudaSlice<f32>,
        dt_bias: &CudaSlice<f32>,
        state_in: &CudaSlice<f32>,
        rec_k: &mut CudaSlice<f32>,
        rec_v: &mut CudaSlice<f32>,
        rec_db: &mut CudaSlice<f32>,
        core_out: &mut impl DeviceOut<bf16>,
        branch_parent_ptr: Option<&CudaSlice<i32>>,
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
        let bp_addr = branch_parent_ptr.map_or(0u64, |b| b.device_ptr(stream).0);
        // SAFETY: buffer shapes validated by model allocation.
        unsafe {
            stream
                .launch_builder(&self.gdn_recurrence_verify_record)
                .arg(&conv_qkv)
                .arg(&b_in)
                .arg(&a_in)
                .arg(a_log)
                .arg(dt_bias)
                .arg(state_in)
                .arg(rec_k)
                .arg(rec_v)
                .arg(rec_db)
                .arg(&mut core_out)
                .arg(&bp_addr)
                .arg(&rows_i)
                .arg(&key_heads_i)
                .arg(&value_heads_i)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(value_heads * 4)?, 1, 1),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Replays `keep` (`1..=8`) recorded GDN updates onto `state` in-place AND fuses the `conv`
    /// rollback copy (`conv_src -> conv_dst`) after verify commit.
    ///
    /// # Errors
    ///
    /// Returns an error if shapes are invalid or the CUDA launch fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn gdn_commit_replay(
        &self,
        stream: &Arc<CudaStream>,
        rec_k: &CudaSlice<f32>,
        rec_v: &CudaSlice<f32>,
        rec_db: &CudaSlice<f32>,
        state: &mut CudaSlice<f32>,
        conv_src: &impl DeviceIn<bf16>,
        conv_dst: &mut CudaSlice<bf16>,
        keep: usize,
        key_heads: usize,
        value_heads: usize,
    ) -> anyhow::Result<()> {
        let conv_src = conv_src.view();
        let conv_elems = i32::try_from(conv_dst.len())?;
        let keep_i = i32::try_from(keep)?;
        let key_heads_i = i32::try_from(key_heads)?;
        let value_heads_i = i32::try_from(value_heads)?;
        // SAFETY: buffer shapes validated by model allocation.
        unsafe {
            stream
                .launch_builder(&self.gdn_commit_replay)
                .arg(rec_k)
                .arg(rec_v)
                .arg(rec_db)
                .arg(state)
                .arg(&conv_src)
                .arg(conv_dst)
                .arg(&conv_elems)
                .arg(&keep_i)
                .arg(&key_heads_i)
                .arg(&value_heads_i)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(value_heads * 4)?, 1, 1),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Batched in-place post-verify GDN state commit across all `num_layers` GDN layers in ONE
    /// kernel launch (`layer_ptrs` holds 6 u64 device addresses per layer).
    ///
    /// # Errors
    ///
    /// Returns an error if dimensions overflow or the CUDA launch fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the batched GDN commit CUDA kernel signature"
    )]
    pub fn gdn_commit_replay_batch(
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
        self.gdn_commit_replay_batch_slot(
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
        reason = "mirrors the batched GDN commit CUDA kernel signature with optional device slot"
    )]
    pub fn gdn_commit_replay_batch_slot(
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
                .launch_builder(&self.gdn_commit_replay_batch)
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
                    grid_dim: (u32::try_from(value_heads * 8)?, grid_y, 1),
                    block_dim: (BLOCK_128, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }
    ///
    /// # Errors
    ///
    /// Returns an error if shapes are invalid or the CUDA launch fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the paired BF16 projection CUDA kernel signature"
    )]
    pub fn small_bf16_k2048_rows(
        &self,
        stream: &Arc<CudaStream>,
        w0: &impl DeviceIn<bf16>,
        w1: &impl DeviceIn<bf16>,
        x: &impl DeviceIn<bf16>,
        out0: &mut impl DeviceOut<bf16>,
        out1: &mut impl DeviceOut<bf16>,
        rows: usize,
        n0: usize,
        n1: usize,
    ) -> anyhow::Result<()> {
        ensure!(
            (1..=256).contains(&rows),
            "small_bf16_k2048_rows requires 1..=256 rows"
        );
        let w0 = w0.view();
        let w1 = w1.view();
        let x = x.view();
        let mut out0 = out0.view_mut();
        let mut out1 = out1.view_mut();
        ensure!(w0.len() >= n0 * 2048 && w1.len() >= n1 * 2048 && x.len() >= rows * 2048);
        ensure!(out0.len() >= rows * n0 && out1.len() >= rows * n1);
        if rows > 8 && n0 == 1 && n1 == 0 {
            let cfg = LaunchConfig {
                grid_dim: (u32::try_from(rows)?, 1, 1),
                block_dim: (BLOCK_128, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut args = KernelArgs::default();
            args.ptr(&w0, stream)
                .ptr(&x, stream)
                .ptr_mut(&mut out0, stream)
                .i32(i32::try_from(rows)?);
            // SAFETY: `w0` is `[1, 2048]`, `x` is `[rows, 2048]`, `out0` is `[rows, 1]`; only read-only `w0` is loaded before `pdl_wait()`.
            unsafe {
                args.launch_pdl(stream, &self.small_bf16_k2048_n1_batch, cfg)?;
            }
            return Ok(());
        }
        let rows_i = i32::try_from(rows)?;
        let n0_i = i32::try_from(n0)?;
        let n1_i = i32::try_from(n1)?;
        if rows <= 8 {
            if n0 + n1 > 128 {
                return self.laminar.launch_qwen4_small_bf16_k2048_rows_t8(
                    stream,
                    (u32::try_from((n0 + n1).div_ceil(8))?, 1, 1),
                    &w0,
                    &w1,
                    &x,
                    &mut out0,
                    &mut out1,
                    rows_i,
                    n0_i,
                    n1_i,
                );
            }
            return self.laminar.launch_qwen4_small_bf16_k2048_rows(
                stream,
                (u32::try_from((n0 + n1).div_ceil(4))?, 1, 1),
                &w0,
                &w1,
                &x,
                &mut out0,
                &mut out1,
                rows_i,
                n0_i,
                n1_i,
            );
        }
        if n0 + n1 <= 64 {
            return self.laminar.launch_qwen4_small_bf16_k2048_rows(
                stream,
                (
                    u32::try_from((n0 + n1).div_ceil(4))?,
                    u32::try_from(rows.div_ceil(8))?,
                    1,
                ),
                &w0,
                &w1,
                &x,
                &mut out0,
                &mut out1,
                rows_i,
                n0_i,
                n1_i,
            );
        }
        self.laminar.launch_qwen4_small_bf16_k2048_rows16(
            stream,
            (
                u32::try_from((n0 + n1).div_ceil(8))?,
                u32::try_from(rows.div_ceil(16))?,
                1,
            ),
            &w0,
            &w1,
            &x,
            &mut out0,
            &mut out1,
            rows_i,
            n0_i,
            n1_i,
        )
    }

    /// Fused MoE router BF16 GEMV (`[256, 2048]`) + `shared_expert_gate` (`[1, 2048]`) +
    /// softmax/top-K selection (`rows` in `1..=8`, `num_experts == 256`, `top_k <= 16`).
    ///
    /// # Errors
    ///
    /// Returns an error if shapes are invalid or the CUDA launch fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the fused MoE router GEMV + top-K CUDA kernel signature"
    )]
    pub fn moe_router_gemv_top8_bf16(
        &self,
        stream: &Arc<CudaStream>,
        router_w: &impl DeviceIn<bf16>,
        shared_gate_w: &impl DeviceIn<bf16>,
        x: &impl DeviceIn<bf16>,
        router_logits: &mut impl DeviceOut<bf16>,
        shared_gate_out: &mut impl DeviceOut<bf16>,
        topk_ids: &mut CudaSlice<i32>,
        topk_weights: &mut CudaSlice<f32>,
        done_counter: &mut CudaSlice<u32>,
        rows: usize,
        top_k: usize,
        norm_topk: bool,
    ) -> anyhow::Result<()> {
        ensure!(
            (1..=8).contains(&rows),
            "moe_router_gemv_top8_bf16 requires 1..=8 rows"
        );
        ensure!(
            (1..=16).contains(&top_k),
            "moe_router_gemv_top8_bf16 requires 1..=16 top_k"
        );
        if rows == 1 {
            let router_w = router_w.view();
            let shared_gate_w = shared_gate_w.view();
            let x = x.view();
            let mut router_logits = router_logits.view_mut();
            let mut shared_gate_out = shared_gate_out.view_mut();
            ensure!(router_w.len() >= 256 * 2048 && shared_gate_w.len() >= 2048);
            ensure!(x.len() >= 2048 && router_logits.len() >= 256);
            ensure!(!shared_gate_out.is_empty() && !done_counter.is_empty());
            ensure!(topk_ids.len() >= top_k && topk_weights.len() >= top_k);
            let cfg = LaunchConfig {
                grid_dim: (33, 1, 1),
                block_dim: (BLOCK_256, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut args = KernelArgs::default();
            args.ptr(&router_w, stream)
                .ptr(&shared_gate_w, stream)
                .ptr(&x, stream)
                .ptr_mut(&mut router_logits, stream)
                .ptr_mut(&mut shared_gate_out, stream)
                .ptr_mut(topk_ids, stream)
                .ptr_mut(topk_weights, stream)
                .ptr_mut(done_counter, stream)
                .i32(i32::try_from(top_k)?)
                .i32(i32::from(norm_topk));
            // SAFETY: buffer shapes validated above; only read-only weights are preloaded before `pdl_wait()`.
            unsafe {
                args.launch_pdl(stream, &self.moe_router_gemv_top8_bf16_1row_fast, cfg)?;
            }
            return Ok(());
        }
        let router_w = router_w.view();
        let shared_gate_w = shared_gate_w.view();
        let x = x.view();
        let mut router_logits = router_logits.view_mut();
        let mut shared_gate_out = shared_gate_out.view_mut();
        ensure!(router_w.len() >= 256 * 2048 && shared_gate_w.len() >= 2048);
        ensure!(x.len() >= rows * 2048 && router_logits.len() >= rows * 256);
        ensure!(shared_gate_out.len() >= rows && !done_counter.is_empty());
        ensure!(topk_ids.len() >= rows * top_k && topk_weights.len() >= rows * top_k);

        let cfg = LaunchConfig {
            grid_dim: (33, 1, 1),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = KernelArgs::default();
        args.ptr(&router_w, stream)
            .ptr(&shared_gate_w, stream)
            .ptr(&x, stream)
            .ptr_mut(&mut router_logits, stream)
            .ptr_mut(&mut shared_gate_out, stream)
            .ptr_mut(topk_ids, stream)
            .ptr_mut(topk_weights, stream)
            .ptr_mut(done_counter, stream)
            .i32(i32::try_from(rows)?)
            .i32(i32::try_from(top_k)?)
            .i32(i32::from(norm_topk));
        // SAFETY: buffer shapes validated above; kernel preloads read-only weights before `pdl_wait()`.
        unsafe {
            args.launch_pdl(stream, &self.moe_router_gemv_top8_bf16, cfg)?;
        }
        Ok(())
    }
}
