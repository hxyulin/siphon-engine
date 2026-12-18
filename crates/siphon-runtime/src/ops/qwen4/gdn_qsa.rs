//! Qwen 4 Gated DeltaNet (GDN) and QSA single-stream / prefill operator launchers.

use super::*;

impl Qwen4Ops {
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
        let rows_i = i32::try_from(rows)?;
        let ch_i = i32::try_from(channels)?;
        let ch_blocks = u32::try_from(channels.div_ceil(BLOCK_256 as usize))?;
        if rows > 1 {
            let par_ch_blocks = if channels.is_multiple_of(8) {
                u32::try_from((channels / 8).div_ceil(BLOCK_256 as usize))?
            } else {
                ch_blocks
            };
            // SAFETY: parallel read-only pass over `conv_state` followed by state update.
            unsafe {
                stream
                    .launch_builder(&self.gdn_conv1d_silu_parallel)
                    .arg(&x)
                    .arg(weight)
                    .arg(&*conv_state)
                    .arg(&mut out)
                    .arg(&rows_i)
                    .arg(&ch_i)
                    .launch(LaunchConfig {
                        grid_dim: (u32::try_from(rows.div_ceil(32))?, par_ch_blocks, 1),
                        block_dim: (BLOCK_256, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
                stream
                    .launch_builder(&self.gdn_conv1d_update_state)
                    .arg(&x)
                    .arg(conv_state)
                    .arg(&rows_i)
                    .arg(&ch_i)
                    .launch(LaunchConfig {
                        grid_dim: (ch_blocks, 1, 1),
                        block_dim: (BLOCK_256, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
        } else {
            let cfg = LaunchConfig {
                grid_dim: (ch_blocks, 1, 1),
                block_dim: (BLOCK_256, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut args = KernelArgs::default();
            args.ptr(&x, stream)
                .ptr(weight, stream)
                .ptr_mut(conv_state, stream)
                .ptr_mut(&mut out, stream)
                .i32(rows_i)
                .i32(ch_i);
            // SAFETY: buffer shapes validated by model allocation; only read-only `weight` is preloaded before `pdl_wait()`.
            unsafe {
                args.launch_pdl(stream, &self.gdn_conv1d_silu, cfg)?;
            }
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
        let rows_i = i32::try_from(rows)?;
        let key_heads_i = i32::try_from(key_heads)?;
        let value_heads_i = i32::try_from(value_heads)?;
        if rows >= 32 {
            let cfg = LaunchConfig {
                grid_dim: (u32::try_from(value_heads * 4)?, 1, 1),
                block_dim: (BLOCK_256, 1, 1),
                shared_mem_bytes: 0,
            };
            // SAFETY: state is `[value_heads, 128, 128]` F32 and outputs are sized for `rows`.
            unsafe {
                stream
                    .launch_builder(&self.gdn_prefill_chunk32)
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
        } else {
            let cfg = LaunchConfig {
                grid_dim: (u32::try_from(value_heads * 8)?, 1, 1),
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
                .i32(rows_i)
                .i32(key_heads_i)
                .i32(value_heads_i);
            // SAFETY: state is `[value_heads, 128, 128]` F32; only read-only `a_log`/`dt_bias` preloaded before `pdl_wait()`.
            unsafe {
                args.launch_pdl(stream, &self.gdn_recurrence, cfg)?;
            }
        }
        Ok(())
    }

    /// 3-stage Chunk-64 Tensor Core Gated DeltaNet prefill (`rows >= 64`).
    ///
    /// Decouples intra-chunk WY setup (`qwen4_gdn_chunk64_wy`) and output (`qwen4_gdn_chunk64_out`)
    /// across `(ceil(rows / 64), value_heads)` parallel CTAs from the slim 3-GEMM/chunk state
    /// scan (`qwen4_gdn_chunk64_state`). Falls back to [`Self::gdn_recurrence`] when `rows < 64`
    /// or scratch capacity is exceeded.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature plus reusable Chunk-64 scratch"
    )]
    pub fn gdn_prefill_chunk64(
        &self,
        stream: &Arc<CudaStream>,
        conv_qkv: &impl DeviceIn<bf16>,
        b_in: &impl DeviceIn<bf16>,
        a_in: &impl DeviceIn<bf16>,
        a_log: &CudaSlice<f32>,
        dt_bias: &CudaSlice<f32>,
        state: &mut CudaSlice<f32>,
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
            return self.gdn_recurrence(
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
                .launch_builder(&self.gdn_chunk64_state)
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
        let cfg = if total_heads >= 128 {
            LaunchConfig {
                grid_dim: (u32::try_from(total_heads.div_ceil(4))?, 1, 1),
                block_dim: (BLOCK_128, 1, 1),
                shared_mem_bytes: 0,
            }
        } else {
            LaunchConfig {
                grid_dim: (u32::try_from(total_heads)?, 1, 1),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            }
        };
        let th_i = i32::try_from(total_heads)?;
        let sig_i = i32::from(use_sigmoid);
        if total_heads >= 1024 {
            let vec_cfg = LaunchConfig {
                grid_dim: (u32::try_from(total_heads.div_ceil(4))?, 1, 1),
                block_dim: (BLOCK_128, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut args = KernelArgs::default();
            args.ptr(&x, stream)
                .ptr(&gate, stream)
                .ptr(weight, stream)
                .ptr_mut(&mut out, stream)
                .u64(0)
                .u64(0)
                .i32(th_i)
                .f32(eps)
                .i32(sig_i);
            // SAFETY: 4 warps/CTA, 1 warp per 128-dim head with uint2 coalesced loads/stores;
            // only read-only `weight` is preloaded before `pdl_wait()`.
            unsafe {
                args.launch_pdl(stream, &self.rms_norm_gated_vec4, vec_cfg)?;
            }
            return Ok(());
        }
        let mut args = KernelArgs::default();
        args.ptr(&x, stream)
            .ptr(&gate, stream)
            .ptr(weight, stream)
            .ptr_mut(&mut out, stream)
            .i32(th_i)
            .f32(eps)
            .i32(sig_i);
        // SAFETY: buffer shapes validated by model allocation; only read-only `weight` is preloaded before `pdl_wait()`.
        unsafe {
            args.launch_pdl(stream, &self.rms_norm_gated, cfg)?;
        }
        Ok(())
    }

    /// Fused prefill `rms_norm_gated` directly into MXFP8 `(x_q, x_s)` (skipping BF16 output
    /// DRAM write when followed immediately by FP8 `out_proj` on `sm_120a`).
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn rms_norm_gated_mxfp8(
        &self,
        stream: &Arc<CudaStream>,
        x: &impl DeviceIn<bf16>,
        gate: &impl DeviceIn<bf16>,
        weight: &CudaSlice<bf16>,
        x_q: &mut CudaViewMut<'_, u8>,
        x_s: &mut CudaViewMut<'_, u8>,
        total_heads: usize,
        eps: f32,
        use_sigmoid: bool,
    ) -> anyhow::Result<()> {
        let x = x.view();
        let gate = gate.view();
        let vec_cfg = LaunchConfig {
            grid_dim: (u32::try_from(total_heads.div_ceil(4))?, 1, 1),
            block_dim: (BLOCK_128, 1, 1),
            shared_mem_bytes: 0,
        };
        let th_i = i32::try_from(total_heads)?;
        let sig_i = i32::from(use_sigmoid);
        let mut args = KernelArgs::default();
        args.ptr(&x, stream)
            .ptr(&gate, stream)
            .ptr(weight, stream)
            .u64(0)
            .ptr_mut(x_q, stream)
            .ptr_mut(x_s, stream)
            .i32(th_i)
            .f32(eps)
            .i32(sig_i);
        // SAFETY: `x_q` / `x_s` sized for `total_heads * 128` MXFP8 values and scales;
        // only read-only `weight` is preloaded before `pdl_wait()`.
        unsafe {
            args.launch_pdl(stream, &self.rms_norm_gated_vec4, vec_cfg)?;
        }
        Ok(())
    }

    /// Scatters `[count, hidden]` BF16 visual embeddings into `dst[(dst_row..dst_row+count), 0..hc_count, hidden]`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA scatter kernel signature"
    )]
    pub fn scatter_hyper(
        &self,
        stream: &Arc<CudaStream>,
        src: &impl DeviceIn<bf16>,
        dst: &mut impl DeviceOut<bf16>,
        dst_row: usize,
        count: usize,
        hidden: usize,
        hc_count: usize,
    ) -> anyhow::Result<()> {
        if count == 0 {
            return Ok(());
        }
        ensure!(hidden.is_multiple_of(8));
        let src = src.view();
        let mut dst = dst.view_mut();
        ensure!(src.len() >= count * hidden);
        ensure!(dst.len() >= (dst_row + count) * hc_count * hidden);
        let dst_row_i = i32::try_from(dst_row)?;
        let count_i = i32::try_from(count)?;
        let hidden_i = i32::try_from(hidden)?;
        let hc_i = i32::try_from(hc_count)?;
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(count)?, 1, 1),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: slice lengths validated above; hidden is a multiple of 8 for uint4 access.
        unsafe {
            stream
                .launch_builder(&self.scatter_hyper)
                .arg(&src)
                .arg(&mut dst)
                .arg(&dst_row_i)
                .arg(&count_i)
                .arg(&hidden_i)
                .arg(&hc_i)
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
        branch_parent_ptr: Option<&CudaSlice<i32>>,
        rows: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        eps: f32,
        rope_theta: f32,
    ) -> anyhow::Result<()> {
        self.qsa_prep_kv_mrope(
            stream,
            q_proj_out,
            k_proj_out,
            v_proj_out,
            q_norm_w,
            k_norm_w,
            q_out,
            gate_out,
            k_cache,
            v_cache,
            start_pos_ptr,
            branch_parent_ptr,
            None,
            rows,
            num_q_heads,
            num_kv_heads,
            eps,
            rope_theta,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature with optional 3D M-RoPE"
    )]
    pub fn qsa_prep_kv_mrope(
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
        branch_parent_ptr: Option<&CudaSlice<i32>>,
        mrope: Option<MropeChunk<'_>>,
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
        let bp_addr = branch_parent_ptr.map_or(0u64, |b| b.device_ptr(stream).0);
        let rd_addr = rope_delta_addr(stream, start_pos_ptr);
        let (mt, mh, mw) = mrope.map_or((0u64, 0u64, 0u64), |m| m.chunk_addrs(stream));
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
                .arg(&bp_addr)
                .arg(&rd_addr)
                .arg(&mt)
                .arg(&mh)
                .arg(&mw)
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
        self.qsa_indexer_mrope(
            stream,
            idx_qk,
            q_ln_w,
            k_ln_w,
            q_idx_out,
            idx_tail,
            k_comp_cache,
            selected_groups,
            score_scratch,
            start_pos_ptr,
            None,
            rows,
            group_budget,
            max_groups,
            eps,
            rope_theta,
            run_select,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature with optional 3D M-RoPE"
    )]
    pub fn qsa_indexer_mrope(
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
        mrope: Option<MropeChunk<'_>>,
        rows: usize,
        group_budget: usize,
        max_groups: usize,
        eps: f32,
        rope_theta: f32,
        run_select: bool,
    ) -> anyhow::Result<()> {
        let k_comp_ptr = k_comp_cache.device_ptr_mut(stream).0;
        self.qsa_indexer_mrope_raw(
            stream,
            idx_qk,
            q_ln_w,
            k_ln_w,
            q_idx_out,
            idx_tail,
            k_comp_ptr,
            false,
            selected_groups,
            score_scratch,
            start_pos_ptr,
            mrope,
            rows,
            group_budget,
            max_groups,
            eps,
            rope_theta,
            run_select,
        )
    }

    /// Raw-pointer variant of [`Self::qsa_indexer_mrope`] supporting both BF16 (`idx_fp8 = false`)
    /// and packed 8-group FP8 (`idx_fp8 = true`) compressed indexer key caches.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature with optional 3D M-RoPE and FP8 indexer cache"
    )]
    pub fn qsa_indexer_mrope_raw(
        &self,
        stream: &Arc<CudaStream>,
        idx_qk: &impl DeviceIn<bf16>,
        q_ln_w: &CudaSlice<bf16>,
        k_ln_w: &CudaSlice<bf16>,
        q_idx_out: &mut CudaSlice<bf16>,
        idx_tail: &mut CudaSlice<bf16>,
        k_comp_ptr: u64,
        idx_fp8: bool,
        selected_groups: &mut CudaSlice<i32>,
        score_scratch: &mut CudaSlice<f32>,
        start_pos_ptr: &CudaSlice<i32>,
        mrope: Option<MropeChunk<'_>>,
        rows: usize,
        group_budget: usize,
        max_groups: usize,
        eps: f32,
        rope_theta: f32,
        run_select: bool,
    ) -> anyhow::Result<()> {
        let idx_qk = idx_qk.view();
        let rows_i = i32::try_from(rows)?;
        let rd_addr = rope_delta_addr(stream, start_pos_ptr);
        // SAFETY: buffers sized for `rows` and `max_groups`.
        unsafe {
            if run_select && rows < 4 && mrope.is_none() {
                let fused_cfg = LaunchConfig {
                    grid_dim: (u32::try_from(rows * 4 + 1)?, 1, 1),
                    block_dim: (BLOCK_128, 1, 1),
                    shared_mem_bytes: 0,
                };
                let mut fused_args = KernelArgs::default();
                fused_args
                    .ptr(&idx_qk, stream)
                    .ptr(q_ln_w, stream)
                    .ptr(k_ln_w, stream)
                    .ptr_mut(&mut *q_idx_out, stream)
                    .ptr_mut(idx_tail, stream)
                    .u64(k_comp_ptr)
                    .ptr(start_pos_ptr, stream)
                    .u64(rd_addr)
                    .i32(rows_i)
                    .f32(eps)
                    .f32(rope_theta);
                let fused_fn = if idx_fp8 {
                    &self.qsa_indexer_prep_q_update_k_fp8
                } else {
                    &self.qsa_indexer_prep_q_update_k
                };
                fused_args.launch_pdl(stream, fused_fn, fused_cfg)?;
            } else {
                let use_prefill = rows > 16 || mrope.is_some();
                let mut prep_args = KernelArgs::default();
                prep_args
                    .ptr(&idx_qk, stream)
                    .ptr(q_ln_w, stream)
                    .ptr_mut(&mut *q_idx_out, stream)
                    .ptr(start_pos_ptr, stream)
                    .u64(rd_addr);
                if use_prefill {
                    let (mt, mh, mw) = mrope.map_or((0u64, 0u64, 0u64), |m| m.chunk_addrs(stream));
                    prep_args.u64(mt).u64(mh).u64(mw);
                }
                prep_args.i32(rows_i).f32(eps).f32(rope_theta);
                if use_prefill {
                    let prep_cfg = LaunchConfig {
                        grid_dim: (u32::try_from(rows)?, 1, 1),
                        block_dim: (BLOCK_128, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    prep_args.launch(stream, &self.qsa_indexer_prep_q_prefill, prep_cfg)?;
                } else {
                    let prep_cfg = LaunchConfig {
                        grid_dim: (u32::try_from(rows * 4)?, 1, 1),
                        block_dim: (BLOCK_128, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    prep_args.launch_pdl(stream, &self.qsa_indexer_prep_q, prep_cfg)?;
                }
                self.qsa_indexer_update_k_only_mrope_raw(
                    stream,
                    &idx_qk,
                    k_ln_w,
                    idx_tail,
                    k_comp_ptr,
                    idx_fp8,
                    start_pos_ptr,
                    mrope,
                    rows,
                    eps,
                    rope_theta,
                )?;
            }
            if run_select {
                self.launch_qsa_indexer_select(
                    stream,
                    q_idx_out,
                    k_comp_ptr,
                    idx_fp8,
                    selected_groups,
                    score_scratch,
                    start_pos_ptr,
                    rows,
                    group_budget,
                    max_groups,
                )?;
            }
        }
        Ok(())
    }

    /// Updates QSA indexer compressed keys only (skips `qsa_indexer_prep_q` when in dense mode
    /// `pos + rows <= indexer_budget` where top-k group selection does not run).
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn qsa_indexer_update_k_only(
        &self,
        stream: &Arc<CudaStream>,
        idx_qk: &impl DeviceIn<bf16>,
        k_ln_w: &CudaSlice<bf16>,
        idx_tail: &mut CudaSlice<bf16>,
        k_comp_cache: &mut CudaSlice<bf16>,
        start_pos_ptr: &CudaSlice<i32>,
        rows: usize,
        eps: f32,
        rope_theta: f32,
    ) -> anyhow::Result<()> {
        let k_comp_ptr = k_comp_cache.device_ptr_mut(stream).0;
        self.qsa_indexer_update_k_only_mrope_raw(
            stream,
            idx_qk,
            k_ln_w,
            idx_tail,
            k_comp_ptr,
            false,
            start_pos_ptr,
            None,
            rows,
            eps,
            rope_theta,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature with optional 3D M-RoPE and FP8 indexer cache"
    )]
    pub fn qsa_indexer_update_k_only_mrope_raw(
        &self,
        stream: &Arc<CudaStream>,
        idx_qk: &impl DeviceIn<bf16>,
        k_ln_w: &CudaSlice<bf16>,
        idx_tail: &mut CudaSlice<bf16>,
        k_comp_ptr: u64,
        idx_fp8: bool,
        start_pos_ptr: &CudaSlice<i32>,
        mrope: Option<MropeChunk<'_>>,
        rows: usize,
        eps: f32,
        rope_theta: f32,
    ) -> anyhow::Result<()> {
        let idx_qk = idx_qk.view();
        let rows_i = i32::try_from(rows)?;
        let rd_addr = rope_delta_addr(stream, start_pos_ptr);
        // SAFETY: buffers sized for `rows` and `max_groups`.
        unsafe {
            if rows >= 4 || mrope.is_some() {
                let (mt, mh, mw, base_i) = if let Some(m) = mrope {
                    (
                        m.full_t.device_ptr(stream).0,
                        m.full_h.device_ptr(stream).0,
                        m.full_w.device_ptr(stream).0,
                        i32::try_from(m.base_pos)?,
                    )
                } else {
                    (0u64, 0u64, 0u64, 0i32)
                };
                let max_groups_in_chunk = u32::try_from(rows.div_ceil(4) + 1)?;
                let groups_fn = if idx_fp8 {
                    &self.qsa_indexer_update_k_groups_fp8
                } else {
                    &self.qsa_indexer_update_k_groups
                };
                stream
                    .launch_builder(groups_fn)
                    .arg(&idx_qk)
                    .arg(k_ln_w)
                    .arg(&*idx_tail)
                    .arg(&k_comp_ptr)
                    .arg(start_pos_ptr)
                    .arg(&rd_addr)
                    .arg(&mt)
                    .arg(&mh)
                    .arg(&mw)
                    .arg(&base_i)
                    .arg(&rows_i)
                    .arg(&eps)
                    .arg(&rope_theta)
                    .launch(LaunchConfig {
                        grid_dim: (max_groups_in_chunk, 1, 1),
                        block_dim: (BLOCK_128, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
                stream
                    .launch_builder(&self.qsa_indexer_update_tail)
                    .arg(&idx_qk)
                    .arg(idx_tail)
                    .arg(start_pos_ptr)
                    .arg(&rows_i)
                    .launch(LaunchConfig {
                        grid_dim: (1, 1, 1),
                        block_dim: (BLOCK_128, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            } else {
                let upd_cfg = LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (BLOCK_128, 1, 1),
                    shared_mem_bytes: 0,
                };
                let mut upd_args = KernelArgs::default();
                upd_args
                    .ptr(&idx_qk, stream)
                    .ptr(k_ln_w, stream)
                    .ptr_mut(idx_tail, stream)
                    .u64(k_comp_ptr)
                    .ptr(start_pos_ptr, stream)
                    .u64(rd_addr)
                    .i32(rows_i)
                    .f32(eps)
                    .f32(rope_theta);
                let upd_fn = if idx_fp8 {
                    &self.laminar.qwen4_qsa_indexer_update_k_fp8
                } else {
                    &self.laminar.qwen4_qsa_indexer_update_k
                };
                upd_args.launch_pdl(stream, upd_fn, upd_cfg)?;
            }
        }
        Ok(())
    }

    /// Launches the 2-stage parallel QSA indexer scorer + 1024-thread radix top-k selector.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub(super) fn launch_qsa_indexer_select(
        &self,
        stream: &Arc<CudaStream>,
        q_idx: &CudaSlice<bf16>,
        k_comp_ptr: u64,
        idx_fp8: bool,
        selected_groups: &mut CudaSlice<i32>,
        score_scratch: &mut CudaSlice<f32>,
        start_pos_ptr: &CudaSlice<i32>,
        rows: usize,
        group_budget: usize,
        max_groups: usize,
    ) -> anyhow::Result<()> {
        let gb_i = i32::try_from(group_budget)?;
        let mg_i = i32::try_from(max_groups)?;
        let g_blocks = u32::try_from(max_groups.div_ceil(16).clamp(1, 1024))?;
        let score_rows = (score_scratch.len() / max_groups.max(1)).max(1);
        let score_tc_fn = if idx_fp8 {
            &self.qsa_indexer_score_tc_fp8
        } else {
            &self.qsa_indexer_score_tc
        };
        let score_fn = if idx_fp8 {
            &self.qsa_indexer_score_fp8
        } else {
            &self.qsa_indexer_score
        };
        let mut r0 = 0usize;
        while r0 < rows {
            let tile = (rows - r0).min(score_rows);
            let row_off_i = i32::try_from(r0)?;
            let tile_i = i32::try_from(tile)?;
            let q_tile = q_idx.slice(r0 * 512..(r0 + tile) * 512);
            let mut sel_tile =
                selected_groups.slice_mut(r0 * group_budget..(r0 + tile) * group_budget);
            // SAFETY: `score_scratch` holds `[score_rows, max_groups]`, `q_tile` holds
            // `[tile, 512]`, `sel_tile` holds `[tile, group_budget]`, and `k_comp_ptr` holds
            // `[max_groups]` in BF16 or packed 8-group FP8 superblocks.
            unsafe {
                if tile >= 16 {
                    let g_blocks_tc = u32::try_from(max_groups.div_ceil(64).clamp(1, 512))?;
                    let y_blocks_tc = u32::try_from(tile.div_ceil(16))?;
                    stream
                        .launch_builder(score_tc_fn)
                        .arg(&q_tile)
                        .arg(&k_comp_ptr)
                        .arg(&mut *score_scratch)
                        .arg(start_pos_ptr)
                        .arg(&row_off_i)
                        .arg(&tile_i)
                        .arg(&gb_i)
                        .arg(&mg_i)
                        .launch(LaunchConfig {
                            grid_dim: (g_blocks_tc, y_blocks_tc, 1),
                            block_dim: (BLOCK_128, 1, 1),
                            shared_mem_bytes: 0,
                        })?;
                } else {
                    let y_blocks = u32::try_from(tile.div_ceil(8))?;
                    let mut score_args = KernelArgs::default();
                    score_args
                        .ptr(&q_tile, stream)
                        .u64(k_comp_ptr)
                        .ptr_mut(&mut *score_scratch, stream)
                        .ptr(start_pos_ptr, stream)
                        .i32(row_off_i)
                        .i32(tile_i)
                        .i32(gb_i)
                        .i32(mg_i);
                    score_args.launch_pdl(
                        stream,
                        score_fn,
                        LaunchConfig {
                            grid_dim: (g_blocks, y_blocks, 1),
                            block_dim: (BLOCK_256, 1, 1),
                            shared_mem_bytes: 0,
                        },
                    )?;
                }
                let mut topk_args = KernelArgs::default();
                topk_args
                    .ptr(&*score_scratch, stream)
                    .ptr_mut(&mut sel_tile, stream)
                    .ptr(start_pos_ptr, stream)
                    .i32(row_off_i)
                    .i32(tile_i)
                    .i32(gb_i)
                    .i32(mg_i);
                topk_args.launch_pdl(
                    stream,
                    &self.qsa_indexer_topk,
                    LaunchConfig {
                        grid_dim: (u32::try_from(tile)?, 1, 1),
                        block_dim: (BLOCK_1024, 1, 1),
                        shared_mem_bytes: 0,
                    },
                )?;
            }
            r0 += tile;
        }
        Ok(())
    }

    /// QSA Q/gate split + QK norm + partial RoPE + per-32-element group FP8-E4M3 KV store.
    ///
    /// Works identically on GPU VRAM and [`crate::gpu::HostMapped`] pinned host RAM.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn qsa_prep_kv_fp8(
        &self,
        stream: &Arc<CudaStream>,
        q_proj_out: &impl DeviceIn<bf16>,
        k_proj_out: &impl DeviceIn<bf16>,
        v_proj_out: &impl DeviceIn<bf16>,
        q_norm_w: &CudaSlice<bf16>,
        k_norm_w: &CudaSlice<bf16>,
        q_out: &mut impl DeviceOut<bf16>,
        gate_out: &mut impl DeviceOut<bf16>,
        k_quant: &mut CudaSlice<u8>,
        k_scales: &mut CudaSlice<bf16>,
        v_quant: &mut CudaSlice<u8>,
        v_scales: &mut CudaSlice<bf16>,
        start_pos_ptr: &CudaSlice<i32>,
        branch_parent_ptr: Option<&CudaSlice<i32>>,
        rows: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        eps: f32,
        rope_theta: f32,
    ) -> anyhow::Result<()> {
        self.qsa_prep_kv_quant(
            stream,
            q_proj_out,
            k_proj_out,
            v_proj_out,
            q_norm_w,
            k_norm_w,
            q_out,
            gate_out,
            k_quant,
            k_scales,
            v_quant,
            v_scales,
            start_pos_ptr,
            branch_parent_ptr,
            None,
            rows,
            num_q_heads,
            num_kv_heads,
            eps,
            rope_theta,
            false,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature with optional 3D M-RoPE"
    )]
    pub fn qsa_prep_kv_fp8_mrope(
        &self,
        stream: &Arc<CudaStream>,
        q_proj_out: &impl DeviceIn<bf16>,
        k_proj_out: &impl DeviceIn<bf16>,
        v_proj_out: &impl DeviceIn<bf16>,
        q_norm_w: &CudaSlice<bf16>,
        k_norm_w: &CudaSlice<bf16>,
        q_out: &mut impl DeviceOut<bf16>,
        gate_out: &mut impl DeviceOut<bf16>,
        k_quant: &mut CudaSlice<u8>,
        k_scales: &mut CudaSlice<bf16>,
        v_quant: &mut CudaSlice<u8>,
        v_scales: &mut CudaSlice<bf16>,
        start_pos_ptr: &CudaSlice<i32>,
        branch_parent_ptr: Option<&CudaSlice<i32>>,
        mrope: Option<MropeChunk<'_>>,
        rows: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        eps: f32,
        rope_theta: f32,
    ) -> anyhow::Result<()> {
        self.qsa_prep_kv_quant(
            stream,
            q_proj_out,
            k_proj_out,
            v_proj_out,
            q_norm_w,
            k_norm_w,
            q_out,
            gate_out,
            k_quant,
            k_scales,
            v_quant,
            v_scales,
            start_pos_ptr,
            branch_parent_ptr,
            mrope,
            rows,
            num_q_heads,
            num_kv_heads,
            eps,
            rope_theta,
            false,
        )
    }

    /// Prepares QSA queries and quantizes K/V per-32-element group to packed NVFP4 (E2M1)
    /// + BF16 scales (`128 B` packed per KV head, halving host RAM & PCIe traffic).
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn qsa_prep_kv_nvfp4(
        &self,
        stream: &Arc<CudaStream>,
        q_proj_out: &impl DeviceIn<bf16>,
        k_proj_out: &impl DeviceIn<bf16>,
        v_proj_out: &impl DeviceIn<bf16>,
        q_norm_w: &CudaSlice<bf16>,
        k_norm_w: &CudaSlice<bf16>,
        q_out: &mut impl DeviceOut<bf16>,
        gate_out: &mut impl DeviceOut<bf16>,
        k_quant: &mut CudaSlice<u8>,
        k_scales: &mut CudaSlice<bf16>,
        v_quant: &mut CudaSlice<u8>,
        v_scales: &mut CudaSlice<bf16>,
        start_pos_ptr: &CudaSlice<i32>,
        branch_parent_ptr: Option<&CudaSlice<i32>>,
        rows: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        eps: f32,
        rope_theta: f32,
    ) -> anyhow::Result<()> {
        self.qsa_prep_kv_quant(
            stream,
            q_proj_out,
            k_proj_out,
            v_proj_out,
            q_norm_w,
            k_norm_w,
            q_out,
            gate_out,
            k_quant,
            k_scales,
            v_quant,
            v_scales,
            start_pos_ptr,
            branch_parent_ptr,
            None,
            rows,
            num_q_heads,
            num_kv_heads,
            eps,
            rope_theta,
            true,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature with optional 3D M-RoPE"
    )]
    pub fn qsa_prep_kv_nvfp4_mrope(
        &self,
        stream: &Arc<CudaStream>,
        q_proj_out: &impl DeviceIn<bf16>,
        k_proj_out: &impl DeviceIn<bf16>,
        v_proj_out: &impl DeviceIn<bf16>,
        q_norm_w: &CudaSlice<bf16>,
        k_norm_w: &CudaSlice<bf16>,
        q_out: &mut impl DeviceOut<bf16>,
        gate_out: &mut impl DeviceOut<bf16>,
        k_quant: &mut CudaSlice<u8>,
        k_scales: &mut CudaSlice<bf16>,
        v_quant: &mut CudaSlice<u8>,
        v_scales: &mut CudaSlice<bf16>,
        start_pos_ptr: &CudaSlice<i32>,
        branch_parent_ptr: Option<&CudaSlice<i32>>,
        mrope: Option<MropeChunk<'_>>,
        rows: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        eps: f32,
        rope_theta: f32,
    ) -> anyhow::Result<()> {
        self.qsa_prep_kv_quant(
            stream,
            q_proj_out,
            k_proj_out,
            v_proj_out,
            q_norm_w,
            k_norm_w,
            q_out,
            gate_out,
            k_quant,
            k_scales,
            v_quant,
            v_scales,
            start_pos_ptr,
            branch_parent_ptr,
            mrope,
            rows,
            num_q_heads,
            num_kv_heads,
            eps,
            rope_theta,
            true,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "shared launcher for FP8 and NVFP4 QSA KV prep"
    )]
    pub(super) fn qsa_prep_kv_quant(
        &self,
        stream: &Arc<CudaStream>,
        q_proj_out: &impl DeviceIn<bf16>,
        k_proj_out: &impl DeviceIn<bf16>,
        v_proj_out: &impl DeviceIn<bf16>,
        q_norm_w: &CudaSlice<bf16>,
        k_norm_w: &CudaSlice<bf16>,
        q_out: &mut impl DeviceOut<bf16>,
        gate_out: &mut impl DeviceOut<bf16>,
        k_quant: &mut CudaSlice<u8>,
        k_scales: &mut CudaSlice<bf16>,
        v_quant: &mut CudaSlice<u8>,
        v_scales: &mut CudaSlice<bf16>,
        start_pos_ptr: &CudaSlice<i32>,
        branch_parent_ptr: Option<&CudaSlice<i32>>,
        mrope: Option<MropeChunk<'_>>,
        rows: usize,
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
        let use_prefill = rows > 32 || mrope.is_some();
        let (func, cfg) = if use_prefill {
            (
                if nvfp4 {
                    &self.qsa_prep_kv_nvfp4_prefill
                } else {
                    &self.qsa_prep_kv_fp8_prefill
                },
                LaunchConfig {
                    grid_dim: (u32::try_from(rows)?, 1, 1),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: 0,
                },
            )
        } else {
            (
                if nvfp4 {
                    &self.qsa_prep_kv_nvfp4
                } else {
                    &self.laminar.qwen4_qsa_prep_kv_fp8
                },
                LaunchConfig {
                    grid_dim: (
                        u32::try_from(rows)?,
                        u32::try_from(num_q_heads + num_kv_heads)?,
                        1,
                    ),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: 0,
                },
            )
        };
        let rows_i = i32::try_from(rows)?;
        let nq_i = i32::try_from(num_q_heads)?;
        let nkv_i = i32::try_from(num_kv_heads)?;
        let rd_addr = rope_delta_addr(stream, start_pos_ptr);
        // SAFETY: FP8/NVFP4 KV caches are sized for capacity >= pos + rows.
        unsafe {
            let mut args = KernelArgs::default();
            args.ptr(&q_proj_out, stream)
                .ptr(&k_proj_out, stream)
                .ptr(&v_proj_out, stream)
                .ptr(q_norm_w, stream)
                .ptr(k_norm_w, stream)
                .ptr_mut(&mut q_out, stream)
                .ptr_mut(&mut gate_out, stream)
                .ptr_mut(k_quant, stream)
                .ptr_mut(k_scales, stream)
                .ptr_mut(v_quant, stream)
                .ptr_mut(v_scales, stream)
                .ptr(start_pos_ptr, stream);
            if use_prefill {
                let (mt, mh, mw) = mrope.map_or((0u64, 0u64, 0u64), |m| m.chunk_addrs(stream));
                args.u64(rd_addr).u64(mt).u64(mh).u64(mw);
            } else {
                if let Some(bp) = branch_parent_ptr {
                    args.ptr(bp, stream);
                } else {
                    args.u64(0u64);
                }
                args.u64(rd_addr);
            }
            args.i32(rows_i)
                .i32(nq_i)
                .i32(nkv_i)
                .f32(eps)
                .f32(rope_theta);
            if use_prefill {
                args.launch(stream, func, cfg)?;
            } else {
                args.launch_pdl(stream, func, cfg)?;
            }
        }
        Ok(())
    }

    /// Fused QSA `prep_kv_fp8` + `indexer_update_k` for small dense batches (`rows <= 16`).
    ///
    /// # Errors
    ///
    /// Returns an error if shapes overflow or the CUDA launch fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the fused QSA KV prep + indexer key update CUDA kernel signature"
    )]
    pub fn qsa_prep_kv_idx_k_fp8(
        &self,
        stream: &Arc<CudaStream>,
        q_proj_out: &impl DeviceIn<bf16>,
        k_proj_out: &impl DeviceIn<bf16>,
        v_proj_out: &impl DeviceIn<bf16>,
        idx_qk: &impl DeviceIn<bf16>,
        q_norm_w: &CudaSlice<bf16>,
        k_norm_w: &CudaSlice<bf16>,
        idx_k_ln_w: &CudaSlice<bf16>,
        q_out: &mut impl DeviceOut<bf16>,
        gate_out: &mut impl DeviceOut<bf16>,
        k_quant: &mut CudaSlice<u8>,
        k_scales: &mut CudaSlice<bf16>,
        v_quant: &mut CudaSlice<u8>,
        v_scales: &mut CudaSlice<bf16>,
        idx_tail: &mut CudaSlice<bf16>,
        k_comp_cache: &mut CudaSlice<bf16>,
        start_pos_ptr: &CudaSlice<i32>,
        rows: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        eps: f32,
        rope_theta: f32,
    ) -> anyhow::Result<()> {
        let k_comp_ptr = k_comp_cache.device_ptr_mut(stream).0;
        self.qsa_prep_kv_idx_k_fp8_raw(
            stream,
            q_proj_out,
            k_proj_out,
            v_proj_out,
            idx_qk,
            q_norm_w,
            k_norm_w,
            idx_k_ln_w,
            q_out,
            gate_out,
            k_quant,
            k_scales,
            v_quant,
            v_scales,
            idx_tail,
            k_comp_ptr,
            false,
            start_pos_ptr,
            rows,
            num_q_heads,
            num_kv_heads,
            eps,
            rope_theta,
        )
    }

    /// Raw-pointer variant of [`Self::qsa_prep_kv_idx_k_fp8`] supporting both BF16 and FP8
    /// compressed indexer key caches.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the fused QSA KV prep + indexer key update CUDA kernel signature"
    )]
    pub fn qsa_prep_kv_idx_k_fp8_raw(
        &self,
        stream: &Arc<CudaStream>,
        q_proj_out: &impl DeviceIn<bf16>,
        k_proj_out: &impl DeviceIn<bf16>,
        v_proj_out: &impl DeviceIn<bf16>,
        idx_qk: &impl DeviceIn<bf16>,
        q_norm_w: &CudaSlice<bf16>,
        k_norm_w: &CudaSlice<bf16>,
        idx_k_ln_w: &CudaSlice<bf16>,
        q_out: &mut impl DeviceOut<bf16>,
        gate_out: &mut impl DeviceOut<bf16>,
        k_quant: &mut CudaSlice<u8>,
        k_scales: &mut CudaSlice<bf16>,
        v_quant: &mut CudaSlice<u8>,
        v_scales: &mut CudaSlice<bf16>,
        idx_tail: &mut CudaSlice<bf16>,
        k_comp_ptr: u64,
        idx_fp8: bool,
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
        let idx_qk = idx_qk.view();
        let mut q_out = q_out.view_mut();
        let mut gate_out = gate_out.view_mut();
        let cfg = LaunchConfig {
            grid_dim: (
                u32::try_from(rows)?,
                u32::try_from(num_q_heads + num_kv_heads + 1)?,
                1,
            ),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        let rows_i = i32::try_from(rows)?;
        let nq_i = i32::try_from(num_q_heads)?;
        let nkv_i = i32::try_from(num_kv_heads)?;
        let rd_addr = rope_delta_addr(stream, start_pos_ptr);
        let func = if idx_fp8 {
            &self.qsa_prep_kv_idx_k_fp8_idxfp8
        } else {
            &self.qsa_prep_kv_idx_k_fp8
        };
        // SAFETY: FP8 KV and indexer buffers cover `pos + rows`; only read-only norm weights
        // are loaded before `pdl_wait()`.
        unsafe {
            let mut args = KernelArgs::default();
            args.ptr(&q_proj_out, stream)
                .ptr(&k_proj_out, stream)
                .ptr(&v_proj_out, stream)
                .ptr(&idx_qk, stream)
                .ptr(q_norm_w, stream)
                .ptr(k_norm_w, stream)
                .ptr(idx_k_ln_w, stream)
                .ptr_mut(&mut q_out, stream)
                .ptr_mut(&mut gate_out, stream)
                .ptr_mut(k_quant, stream)
                .ptr_mut(k_scales, stream)
                .ptr_mut(v_quant, stream)
                .ptr_mut(v_scales, stream)
                .ptr_mut(idx_tail, stream)
                .u64(k_comp_ptr)
                .ptr(start_pos_ptr, stream)
                .u64(rd_addr)
                .i32(rows_i)
                .i32(nq_i)
                .i32(nkv_i)
                .f32(eps)
                .f32(rope_theta);
            args.launch_pdl(stream, func, cfg)?;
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

    pub(super) fn qsa_sparse_gqa8_launch(
        &self,
        rows: usize,
        num_kv_heads: usize,
        use_q4: bool,
    ) -> anyhow::Result<(&CudaFunction, LaunchConfig)> {
        let (func, br, block) = if use_q4 {
            (&self.qsa_attention_fp8_sparse_q4_gqa8, 4usize, BLOCK_128)
        } else {
            (&self.qsa_attention_fp8_sparse_q8_gqa8, 8usize, BLOCK_256)
        };
        Ok((
            func,
            LaunchConfig {
                grid_dim: (
                    u32::try_from(rows.div_ceil(br))?,
                    u32::try_from(num_kv_heads)?,
                    1,
                ),
                block_dim: (block, 1, 1),
                shared_mem_bytes: 0,
            },
        ))
    }

    /// QSA causal GQA + fused `* sigmoid(gate)` over per-32-element group FP8-E4M3 KV caches.
    ///
    /// Works identically on GPU VRAM and [`crate::gpu::HostMapped`] pinned host RAM.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "handles decode split-KV, dense prefill, and sparse q8/q4 split dispatch"
    )]
    pub fn qsa_attention_fp8(
        &self,
        stream: &Arc<CudaStream>,
        q: &impl DeviceIn<bf16>,
        gate: &impl DeviceIn<bf16>,
        k_quant: &CudaSlice<u8>,
        k_scales: &CudaSlice<bf16>,
        v_quant: &CudaSlice<u8>,
        v_scales: &CudaSlice<bf16>,
        selected_groups: &CudaSlice<i32>,
        attn_out: &mut impl DeviceOut<bf16>,
        start_pos_ptr: &CudaSlice<i32>,
        start_pos_hint: Option<usize>,
        rows: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        group_budget: usize,
    ) -> anyhow::Result<()> {
        let q = q.view();
        let gate = gate.view();
        let mut attn_out = attn_out.view_mut();
        let rows_i = i32::try_from(rows)?;
        let nq_i = i32::try_from(num_q_heads)?;
        let nkv_i = i32::try_from(num_kv_heads)?;
        let gb_i = i32::try_from(group_budget)?;
        let zero_off_i = 0i32;
        let null_ptr = 0u64;
        // SAFETY: FP8 KV caches are sized for capacity >= pos + rows.
        unsafe {
            if rows >= 16 && num_q_heads == num_kv_heads * 8 {
                let threshold = group_budget * 8;
                // When a prefill chunk straddles `group_budget * 8` (e.g., 4K boundary in an 8K
                // chunk), run `Br = 8` (`q8`) on the prefix rows and `Br = 4` (`q4`) on the tail
                // rows instead of forcing the entire chunk onto `q4`.
                if rows >= 32
                    && group_budget > 0
                    && let Some(p) = start_pos_hint
                    && p < threshold
                    && p + rows > threshold
                {
                    let split = ((threshold - p).div_ceil(8) * 8).min(rows);
                    if split >= 32 && rows - split >= 32 {
                        let tail = rows - split;
                        let split_i = i32::try_from(split)?;
                        let tail_i = i32::try_from(tail)?;
                        let q_stride = num_q_heads * 256;
                        let (func_q8, cfg_q8) =
                            self.qsa_sparse_gqa8_launch(split, num_kv_heads, false)?;
                        let q_head = q.slice(..split * q_stride);
                        let g_head = gate.slice(..split * q_stride);
                        let sel_head = selected_groups.slice(..split * group_budget);
                        {
                            let mut out_head = attn_out.slice_mut(..split * q_stride);
                            stream
                                .launch_builder(func_q8)
                                .arg(&q_head)
                                .arg(&g_head)
                                .arg(k_quant)
                                .arg(k_scales)
                                .arg(v_quant)
                                .arg(v_scales)
                                .arg(&sel_head)
                                .arg(&sel_head)
                                .arg(&null_ptr)
                                .arg(&mut out_head)
                                .arg(start_pos_ptr)
                                .arg(&zero_off_i)
                                .arg(&split_i)
                                .arg(&nq_i)
                                .arg(&nkv_i)
                                .arg(&gb_i)
                                .launch(cfg_q8)?;
                        }
                        let (func_q4, cfg_q4) =
                            self.qsa_sparse_gqa8_launch(tail, num_kv_heads, true)?;
                        let q_tail = q.slice(split * q_stride..rows * q_stride);
                        let g_tail = gate.slice(split * q_stride..rows * q_stride);
                        let sel_tail =
                            selected_groups.slice(split * group_budget..rows * group_budget);
                        let mut out_tail = attn_out.slice_mut(split * q_stride..rows * q_stride);
                        stream
                            .launch_builder(func_q4)
                            .arg(&q_tail)
                            .arg(&g_tail)
                            .arg(k_quant)
                            .arg(k_scales)
                            .arg(v_quant)
                            .arg(v_scales)
                            .arg(&sel_tail)
                            .arg(&sel_tail)
                            .arg(&null_ptr)
                            .arg(&mut out_tail)
                            .arg(start_pos_ptr)
                            .arg(&split_i)
                            .arg(&tail_i)
                            .arg(&nq_i)
                            .arg(&nkv_i)
                            .arg(&gb_i)
                            .launch(cfg_q4)?;
                        return Ok(());
                    }
                }
                // Past `2x` the sparse group budget (`pos > group_budget * 8`, e.g. > 4K tokens),
                // `Br = 4` (`q4`) shrinks the per-CTA union of selected groups and boosts occupancy
                // from 2 -> 3 CTAs/SM, cutting long-context sparse prefill attention latency.
                let use_q4 = start_pos_hint.is_some_and(|p| p + rows > threshold);
                let (func, cfg) = if rows >= 32 && group_budget > 0 {
                    self.qsa_sparse_gqa8_launch(rows, num_kv_heads, use_q4)?
                } else if rows >= 32 {
                    (
                        &self.qsa_attention_fp8_staged_gqa8,
                        LaunchConfig {
                            grid_dim: (u32::try_from(rows)?, u32::try_from(num_kv_heads)?, 1),
                            block_dim: (BLOCK_128, 1, 1),
                            shared_mem_bytes: 0,
                        },
                    )
                } else {
                    (
                        &self.qsa_attention_fp8_staged_gqa4,
                        LaunchConfig {
                            grid_dim: (u32::try_from(rows)?, u32::try_from(num_kv_heads * 2)?, 1),
                            block_dim: (BLOCK_128, 1, 1),
                            shared_mem_bytes: 0,
                        },
                    )
                };
                stream
                    .launch_builder(func)
                    .arg(&q)
                    .arg(&gate)
                    .arg(k_quant)
                    .arg(k_scales)
                    .arg(v_quant)
                    .arg(v_scales)
                    .arg(selected_groups)
                    .arg(selected_groups)
                    .arg(&null_ptr)
                    .arg(&mut attn_out)
                    .arg(start_pos_ptr)
                    .arg(&zero_off_i)
                    .arg(&rows_i)
                    .arg(&nq_i)
                    .arg(&nkv_i)
                    .arg(&gb_i)
                    .launch(cfg)?;
            } else {
                let cfg = LaunchConfig {
                    grid_dim: (u32::try_from(rows)?, u32::try_from(num_q_heads)?, 1),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: 0,
                };
                stream
                    .launch_builder(&self.qsa_attention_fp8)
                    .arg(&q)
                    .arg(&gate)
                    .arg(k_quant)
                    .arg(k_scales)
                    .arg(v_quant)
                    .arg(v_scales)
                    .arg(selected_groups)
                    .arg(&mut attn_out)
                    .arg(start_pos_ptr)
                    .arg(&rows_i)
                    .arg(&nq_i)
                    .arg(&nkv_i)
                    .arg(&gb_i)
                    .launch(cfg)?;
            }
        }
        Ok(())
    }

    /// Multi-row dense causal FlashAttention-2 GQA-8 FP8 QSA prefill (`Br = 8`, `Bc = 32`).
    ///
    /// Caller must ensure every row in the chunk is dense (`start_pos + rows <= group_budget * 4`)
    /// and `num_q_heads == num_kv_heads * 8`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the CUDA kernel signature"
    )]
    pub fn qsa_attention_fp8_dense(
        &self,
        stream: &Arc<CudaStream>,
        q: &impl DeviceIn<bf16>,
        gate: &impl DeviceIn<bf16>,
        k_quant: &CudaSlice<u8>,
        k_scales: &CudaSlice<bf16>,
        v_quant: &CudaSlice<u8>,
        v_scales: &CudaSlice<bf16>,
        attn_out: &mut impl DeviceOut<bf16>,
        start_pos_ptr: &CudaSlice<i32>,
        rows: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
    ) -> anyhow::Result<()> {
        ensure!(
            num_q_heads == num_kv_heads * 8,
            "qsa_attention_fp8_dense requires GQA-8"
        );
        let q = q.view();
        let gate = gate.view();
        let mut attn_out = attn_out.view_mut();
        let rows_i = i32::try_from(rows)?;
        let nq_i = i32::try_from(num_q_heads)?;
        let nkv_i = i32::try_from(num_kv_heads)?;
        // SAFETY: FP8 KV caches are sized for capacity >= pos + rows; dense chunk has no selection.
        unsafe {
            stream
                .launch_builder(&self.qsa_attention_fp8_dense_gqa8)
                .arg(&q)
                .arg(&gate)
                .arg(k_quant)
                .arg(k_scales)
                .arg(v_quant)
                .arg(v_scales)
                .arg(&mut attn_out)
                .arg(start_pos_ptr)
                .arg(&rows_i)
                .arg(&nq_i)
                .arg(&nkv_i)
                .launch(LaunchConfig {
                    grid_dim: (
                        u32::try_from(rows.div_ceil(8))?,
                        u32::try_from(num_kv_heads)?,
                        1,
                    ),
                    block_dim: (BLOCK_256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Split-KV Tensor Core GQA-8 QSA attention for small batches (`rows <= split.max_rows`)
    /// over GPU FP8-E4M3 KV caches. Uses a fixed `32`-split reduction across `rows = 1..=8` so
    /// single-token decode and speculative verify are bit-exact row-invariant.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the split-KV CUDA kernel signature"
    )]
    pub fn qsa_attention_fp8_split(
        &self,
        stream: &Arc<CudaStream>,
        q: &impl DeviceIn<bf16>,
        gate: &impl DeviceIn<bf16>,
        k_quant: &CudaSlice<u8>,
        k_scales: &CudaSlice<bf16>,
        v_quant: &CudaSlice<u8>,
        v_scales: &CudaSlice<bf16>,
        selected_groups: &impl DeviceIn<i32>,
        split: &mut QsaSplitScratch,
        attn_out: &mut impl DeviceOut<bf16>,
        start_pos_ptr: &CudaSlice<i32>,
        branch_parent_ptr: Option<&CudaSlice<i32>>,
        rows: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        group_budget: usize,
    ) -> anyhow::Result<()> {
        ensure!(
            rows <= split.max_rows
                && num_q_heads == split.num_q_heads
                && num_q_heads == num_kv_heads * 8,
            "qsa_attention_fp8_split requires rows <= {} and GQA-8 with {} Q heads",
            split.max_rows,
            split.num_q_heads
        );
        let q = q.view();
        let gate = gate.view();
        let selected_groups = selected_groups.view();
        let mut attn_out = attn_out.view_mut();
        let rows_i = i32::try_from(rows)?;
        let nq_i = i32::try_from(num_q_heads)?;
        let nkv_i = i32::try_from(num_kv_heads)?;
        let gb_i = i32::try_from(group_budget)?;
        let zero_off_i = 0i32;
        let null_ptr = 0u64;
        // SAFETY: `split` buffers hold `[max_rows, num_q_heads, 64]` partials; KV caches cover `pos + rows`.
        unsafe {
            let mut split_args = KernelArgs::default();
            split_args
                .ptr(&q, stream)
                .ptr(k_quant, stream)
                .ptr(k_scales, stream)
                .ptr(v_quant, stream)
                .ptr(v_scales, stream)
                .ptr(&selected_groups, stream)
                .ptr(&selected_groups, stream)
                .u64(null_ptr)
                .ptr_mut(&mut split.part_m, stream)
                .ptr_mut(&mut split.part_l, stream)
                .ptr_mut(&mut split.part_o, stream)
                .ptr(start_pos_ptr, stream);
            if let Some(bp) = branch_parent_ptr {
                split_args.ptr(bp, stream);
            } else {
                split_args.u64(null_ptr);
            }
            split_args
                .i32(zero_off_i)
                .i32(rows_i)
                .i32(nq_i)
                .i32(nkv_i)
                .i32(gb_i);
            split_args.launch_pdl(
                stream,
                &self.laminar.qwen4_qsa_attention_fp8_split_gqa8,
                LaunchConfig {
                    grid_dim: (
                        u32::try_from(rows)?,
                        u32::try_from(num_kv_heads)?,
                        u32::try_from(QsaSplitScratch::SPLITS)?,
                    ),
                    block_dim: (64, 1, 1),
                    shared_mem_bytes: 0,
                },
            )?;
            self.laminar.launch_qwen4_qsa_attention_fp8_split_reduce(
                stream,
                (u32::try_from(rows)?, u32::try_from(num_q_heads)?, 8),
                &split.part_m,
                &split.part_l,
                &split.part_o,
                &gate,
                &mut attn_out,
                rows_i,
                nq_i,
            )?;
        }
        Ok(())
    }

    /// Staged GPU-L2 QSA attention for `HostMapped` FP8-g32 KV caches.
    ///
    /// Deduplicates the active selected groups into `stage` so each selected KV token crosses PCIe
    /// once instead of once per Q head × row. Uses stateless SMEM dedup for `rows <= 8` (100%
    /// CUDA-graph safe for decode/verify) and wide epoch-stamped dedup + GQA-4/GQA-8 shared-KV
    /// attention for prefill chunks (`rows > 8`).
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the staged QSA CUDA kernel arguments and tile/dedup dispatch"
    )]
    pub fn qsa_attention_fp8_host_staged(
        &self,
        stream: &Arc<CudaStream>,
        q: &impl DeviceIn<bf16>,
        gate: &impl DeviceIn<bf16>,
        k_quant_host: &CudaSlice<u8>,
        k_scales_host: &CudaSlice<bf16>,
        v_quant_host: &CudaSlice<u8>,
        v_scales_host: &CudaSlice<bf16>,
        selected_groups: &impl DeviceIn<i32>,
        stage: &mut QsaHostStage,
        attn_out: &mut impl DeviceOut<bf16>,
        start_pos_ptr: &CudaSlice<i32>,
        start_pos_hint: Option<usize>,
        rows: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        group_budget: usize,
        dense_chunk: bool,
    ) -> anyhow::Result<()> {
        self.qsa_attention_host_staged_impl(
            stream,
            q,
            gate,
            k_quant_host,
            k_scales_host,
            v_quant_host,
            v_scales_host,
            selected_groups,
            stage,
            attn_out,
            start_pos_ptr,
            start_pos_hint,
            rows,
            num_q_heads,
            num_kv_heads,
            group_budget,
            dense_chunk,
            false,
        )
    }

    /// Staged NVFP4 host-KV QSA attention: streams packed 4-bit E2M1 K/V from `HostMapped` RAM
    /// at half PCIe bandwidth, unpacks E2M1 -> bit-exact E4M3 into `stage`, and runs the existing
    /// FP8 GPU attention kernels.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the staged host-KV QSA attention pipeline"
    )]
    pub fn qsa_attention_nvfp4_host_staged(
        &self,
        stream: &Arc<CudaStream>,
        q: &impl DeviceIn<bf16>,
        gate: &impl DeviceIn<bf16>,
        k_quant_host: &CudaSlice<u8>,
        k_scales_host: &CudaSlice<bf16>,
        v_quant_host: &CudaSlice<u8>,
        v_scales_host: &CudaSlice<bf16>,
        selected_groups: &impl DeviceIn<i32>,
        stage: &mut QsaHostStage,
        attn_out: &mut impl DeviceOut<bf16>,
        start_pos_ptr: &CudaSlice<i32>,
        start_pos_hint: Option<usize>,
        rows: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        group_budget: usize,
        dense_chunk: bool,
    ) -> anyhow::Result<()> {
        self.qsa_attention_host_staged_impl(
            stream,
            q,
            gate,
            k_quant_host,
            k_scales_host,
            v_quant_host,
            v_scales_host,
            selected_groups,
            stage,
            attn_out,
            start_pos_ptr,
            start_pos_hint,
            rows,
            num_q_heads,
            num_kv_heads,
            group_budget,
            dense_chunk,
            true,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "shared staged host-KV pipeline for FP8 and NVFP4"
    )]
    pub(super) fn qsa_attention_host_staged_impl(
        &self,
        stream: &Arc<CudaStream>,
        q: &impl DeviceIn<bf16>,
        gate: &impl DeviceIn<bf16>,
        k_quant_host: &CudaSlice<u8>,
        k_scales_host: &CudaSlice<bf16>,
        v_quant_host: &CudaSlice<u8>,
        v_scales_host: &CudaSlice<bf16>,
        selected_groups: &impl DeviceIn<i32>,
        stage: &mut QsaHostStage,
        attn_out: &mut impl DeviceOut<bf16>,
        start_pos_ptr: &CudaSlice<i32>,
        start_pos_hint: Option<usize>,
        rows: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        group_budget: usize,
        dense_chunk: bool,
        nvfp4: bool,
    ) -> anyhow::Result<()> {
        ensure!(
            num_kv_heads == 2 && group_budget <= 512,
            "staged FP8 host KV requires num_kv_heads=2 and group_budget<=512"
        );
        let q_view = q.view();
        let gate_view = gate.view();
        let sel_view = selected_groups.view();
        let mut out_view = attn_out.view_mut();
        let q_dim = num_q_heads * 256;
        let nq_i = i32::try_from(num_q_heads)?;
        let nkv_i = i32::try_from(num_kv_heads)?;
        let gb_i = i32::try_from(group_budget)?;

        let max_remap_rows = (stage.remapped_sel.len() / group_budget.max(1)).max(8);
        let tile_size = if start_pos_hint.is_none() && rows > 8 && rows <= 32 {
            // Keep `w = 9..=32` speculative verify graphs on 8-row tiles so `qsa_stage_dedup_groups`
            // (stateless SMEM hash table) and `stage.split` remain 100% CUDA-graph-safe.
            8
        } else if dense_chunk || rows <= 8 {
            rows
        } else if let Some(sp) = start_pos_hint
            && (sp + rows) <= stage.max_stage_groups * 4
        {
            // While total prefix tokens <= stage.max_stage_groups * 4 (up to 128K), the entire
            // prefill chunk fits in one single staging pass with zero overflow risk.
            rows.min(max_remap_rows)
        } else {
            (stage.max_stage_groups / group_budget.max(1))
                .max(8)
                .min(max_remap_rows)
        };
        let mut r0 = 0usize;
        while r0 < rows {
            let mut tile = (rows - r0).min(tile_size);
            if !dense_chunk
                && num_q_heads == num_kv_heads * 8
                && group_budget > 0
                && let Some(p) = start_pos_hint
            {
                let threshold = group_budget * 8;
                let cur_p = p + r0;
                if cur_p < threshold && cur_p + tile > threshold {
                    let split = ((threshold - cur_p).div_ceil(8) * 8).min(tile);
                    if split >= 32 && tile - split >= 32 {
                        tile = split;
                    }
                }
            }
            let row_off_i = i32::try_from(r0)?;
            let tile_i = i32::try_from(tile)?;
            let q_slice = q_view.slice(r0 * q_dim..(r0 + tile) * q_dim);
            let gate_slice = gate_view.slice(r0 * q_dim..(r0 + tile) * q_dim);
            let sel_slice = sel_view.slice(r0 * group_budget..(r0 + tile) * group_budget);
            let mut out_slice = out_view.slice_mut(r0 * q_dim..(r0 + tile) * q_dim);

            // SAFETY: `tile <= 8` uses the stateless SMEM hash table (`<= 4096` entries);
            // `tile > 8` uses epoch-stamped global dedup with `unique_groups` bounded by
            // `MAX_STAGE_GROUPS` (`16,384`); in dense mode `start_pos + rows <= 2048 + max_chunk`.
            unsafe {
                if !dense_chunk {
                    if tile <= 8 {
                        stream
                            .launch_builder(&self.qsa_stage_dedup_groups)
                            .arg(&sel_slice)
                            .arg(&mut stage.unique_groups)
                            .arg(&mut stage.remapped_sel)
                            .arg(&mut stage.num_unique_dev)
                            .arg(start_pos_ptr)
                            .arg(&row_off_i)
                            .arg(&tile_i)
                            .arg(&gb_i)
                            .launch(LaunchConfig {
                                grid_dim: (1, 1, 1),
                                block_dim: (BLOCK_256, 1, 1),
                                shared_mem_bytes: 0,
                            })?;
                    } else {
                        if stage.epoch == u32::MAX {
                            stream.memset_zeros(&mut stage.epoch_stamp)?;
                            stage.epoch = 1;
                        } else {
                            stage.epoch += 1;
                        }
                        let epoch = stage.epoch;
                        stream
                            .launch_builder(&self.qsa_stage_dedup_groups_wide)
                            .arg(&sel_slice)
                            .arg(&mut stage.unique_groups)
                            .arg(&mut stage.remapped_sel)
                            .arg(&mut stage.num_unique_dev)
                            .arg(&mut stage.epoch_stamp)
                            .arg(&mut stage.group_to_slot)
                            .arg(start_pos_ptr)
                            .arg(&row_off_i)
                            .arg(&tile_i)
                            .arg(&gb_i)
                            .arg(&epoch)
                            .launch(LaunchConfig {
                                grid_dim: (1, 1, 1),
                                block_dim: (1024, 1, 1),
                                shared_mem_bytes: 0,
                            })?;
                    }
                }
                let stage_fn = if nvfp4 {
                    &self.qsa_stage_kv_nvfp4
                } else {
                    &self.qsa_stage_kv_fp8
                };
                stream
                    .launch_builder(stage_fn)
                    .arg(k_quant_host)
                    .arg(k_scales_host)
                    .arg(v_quant_host)
                    .arg(v_scales_host)
                    .arg(&mut stage.k_q)
                    .arg(&mut stage.k_s)
                    .arg(&mut stage.v_q)
                    .arg(&mut stage.v_s)
                    .arg(&stage.unique_groups)
                    .arg(&stage.num_unique_dev)
                    .arg(start_pos_ptr)
                    .arg(&row_off_i)
                    .arg(&tile_i)
                    .arg(&gb_i)
                    .launch(LaunchConfig {
                        grid_dim: (256, 1, 1),
                        block_dim: (BLOCK_256, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
                if tile >= 32 && num_q_heads == num_kv_heads * 8 && group_budget > 0 {
                    let use_q4 = start_pos_hint.is_some_and(|p| p + r0 + tile > group_budget * 8);
                    let (qsa_fn, qsa_cfg) =
                        self.qsa_sparse_gqa8_launch(tile, num_kv_heads, use_q4)?;
                    stream
                        .launch_builder(qsa_fn)
                        .arg(&q_slice)
                        .arg(&gate_slice)
                        .arg(&stage.k_q)
                        .arg(&stage.k_s)
                        .arg(&stage.v_q)
                        .arg(&stage.v_s)
                        .arg(&sel_slice)
                        .arg(&stage.remapped_sel)
                        .arg(&stage.num_unique_dev)
                        .arg(&mut out_slice)
                        .arg(start_pos_ptr)
                        .arg(&row_off_i)
                        .arg(&tile_i)
                        .arg(&nq_i)
                        .arg(&nkv_i)
                        .arg(&gb_i)
                        .launch(qsa_cfg)?;
                } else if tile >= 16 && num_q_heads == num_kv_heads * 8 {
                    stream
                        .launch_builder(&self.qsa_attention_fp8_staged_gqa4)
                        .arg(&q_slice)
                        .arg(&gate_slice)
                        .arg(&stage.k_q)
                        .arg(&stage.k_s)
                        .arg(&stage.v_q)
                        .arg(&stage.v_s)
                        .arg(&sel_slice)
                        .arg(&stage.remapped_sel)
                        .arg(&stage.num_unique_dev)
                        .arg(&mut out_slice)
                        .arg(start_pos_ptr)
                        .arg(&row_off_i)
                        .arg(&tile_i)
                        .arg(&nq_i)
                        .arg(&nkv_i)
                        .arg(&gb_i)
                        .launch(LaunchConfig {
                            grid_dim: (u32::try_from(tile)?, u32::try_from(num_kv_heads * 2)?, 1),
                            block_dim: (128, 1, 1),
                            shared_mem_bytes: 0,
                        })?;
                } else if tile <= stage.split.max_rows
                    && num_q_heads == stage.split.num_q_heads
                    && num_q_heads == num_kv_heads * 8
                {
                    let null_ptr = 0u64;
                    let mut sp_args = KernelArgs::default();
                    sp_args
                        .ptr(&q_slice, stream)
                        .ptr(&stage.k_q, stream)
                        .ptr(&stage.k_s, stream)
                        .ptr(&stage.v_q, stream)
                        .ptr(&stage.v_s, stream)
                        .ptr(&sel_slice, stream)
                        .ptr(&stage.remapped_sel, stream)
                        .ptr(&stage.num_unique_dev, stream)
                        .ptr_mut(&mut stage.split.part_m, stream)
                        .ptr_mut(&mut stage.split.part_l, stream)
                        .ptr_mut(&mut stage.split.part_o, stream)
                        .ptr(start_pos_ptr, stream)
                        .u64(null_ptr)
                        .i32(row_off_i)
                        .i32(tile_i)
                        .i32(nq_i)
                        .i32(nkv_i)
                        .i32(gb_i);
                    let sp_cfg = LaunchConfig {
                        grid_dim: (
                            u32::try_from(tile)?,
                            u32::try_from(num_kv_heads)?,
                            u32::try_from(QsaSplitScratch::SPLITS)?,
                        ),
                        block_dim: (64, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    sp_args.launch_pdl(
                        stream,
                        &self.laminar.qwen4_qsa_attention_fp8_split_gqa8,
                        sp_cfg,
                    )?;
                    self.laminar.launch_qwen4_qsa_attention_fp8_split_reduce(
                        stream,
                        (u32::try_from(tile)?, u32::try_from(num_q_heads)?, 8),
                        &stage.split.part_m,
                        &stage.split.part_l,
                        &stage.split.part_o,
                        &gate_slice,
                        &mut out_slice,
                        tile_i,
                        nq_i,
                    )?;
                } else {
                    stream
                        .launch_builder(&self.qsa_attention_fp8_staged)
                        .arg(&q_slice)
                        .arg(&gate_slice)
                        .arg(&stage.k_q)
                        .arg(&stage.k_s)
                        .arg(&stage.v_q)
                        .arg(&stage.v_s)
                        .arg(&sel_slice)
                        .arg(&stage.remapped_sel)
                        .arg(&stage.num_unique_dev)
                        .arg(&mut out_slice)
                        .arg(start_pos_ptr)
                        .arg(&row_off_i)
                        .arg(&tile_i)
                        .arg(&nq_i)
                        .arg(&nkv_i)
                        .arg(&gb_i)
                        .launch(LaunchConfig {
                            grid_dim: (u32::try_from(tile)?, u32::try_from(num_q_heads)?, 1),
                            block_dim: (BLOCK_256, 1, 1),
                            shared_mem_bytes: 0,
                        })?;
                }
            }
            r0 += tile;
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
        let rows_i = i32::try_from(rows)?;
        let tk_i = i32::try_from(top_k)?;
        let norm_i = i32::from(norm_topk);
        if num_experts == 256 && top_k <= 16 {
            let cfg = LaunchConfig {
                grid_dim: (u32::try_from(rows)?, 1, 1),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut args = KernelArgs::default();
            args.ptr(&logits, stream)
                .ptr_mut(topk_ids, stream)
                .ptr_mut(topk_weights, stream)
                .i32(rows_i)
                .i32(tk_i)
                .i32(norm_i);
            // SAFETY: output buffers sized for `rows * top_k`, `logits` has `rows * 256` bf16s.
            unsafe {
                args.launch_pdl(stream, &self.moe_router_256, cfg)?;
            }
            return Ok(());
        }
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(rows)?, 1, 1),
            block_dim: (BLOCK_256, 1, 1),
            shared_mem_bytes: 0,
        };
        let ne_i = i32::try_from(num_experts)?;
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
}
