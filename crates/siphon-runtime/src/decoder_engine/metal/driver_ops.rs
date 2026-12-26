//! [`DeviceDriver`] implementation for [`MetalDriver`], including ABI-derived Bernstein hazard
//! masks (`canonical_written_buf_mask`), packed-scalar dispatch, and Metal 4 linear/sparse/Mistral-5
//! fast paths.

use std::sync::OnceLock;

use anyhow::{Context as _, Result, bail};
use siphon::MAX_ATTN_PART_SLOTS;
use siphon_kernels::canonical_written_buf_mask;

use super::{
    DEFAULT_DECODER_METAL4_PREFILL_CHUNK, MAX_GENERIC_METAL_BATCH, MetalBufRange, MetalDriver,
};
use crate::{
    decoder_engine::{
        DEFAULT_DECODER_PREFILL_CHUNK,
        driver::{
            BufSlice, DeviceDriver, DriverCaps, DsaSliceArgs, GdpSliceArgs, GraphMode, KernelArgs,
            KernelId, LinearCtx, MAX_KERNEL_BUFS, MAX_KERNEL_SCALARS, WideResidualArgs,
        },
    },
    linear_weights::{LinearWeight, Nvfp4Linear},
    metal::{
        MetalBuffer, MetalCmdEncoder, MetalPipeline,
        canonical::{
            GemmBf16Params, GemmQkvgParams, dispatch_bf16_gemm, dispatch_nvfp4_gate_up_swiglu,
            dispatch_nvfp4_linear_ex_offset, dispatch_nvfp4_lm_head_offset, dispatch_nvfp4_qkvg,
            metal_dispatch,
        },
        device::MetalShardAllocator,
    },
    weight_loader::DeviceAllocator as _,
};

const fn choose_attn_splits_metal(eff_kv_len: usize, n_toks: usize) -> u32 {
    if n_toks >= 32 || eff_kv_len <= 256 {
        return 1;
    }
    let max_sp = (MAX_ATTN_PART_SLOTS / n_toks) as u32;
    let raw = if n_toks == 1 {
        if eff_kv_len <= 1024 {
            16
        } else if eff_kv_len <= 2048 {
            32
        } else if eff_kv_len <= 131_072 {
            64
        } else {
            128
        }
    } else if n_toks <= 4 {
        if eff_kv_len <= 2048 { 8 } else { 16 }
    } else if eff_kv_len <= 2048 {
        4
    } else {
        8
    };
    if raw > max_sp {
        if max_sp > 0 { max_sp } else { 1 }
    } else {
        raw
    }
}

/// Dispatches an exact-sized packed scalar byte buffer via `MetalCmdEncoder::dispatch`.
pub(super) fn dispatch_metal_packed_bytes(
    cmd: &mut MetalCmdEncoder,
    pipe: &MetalPipeline,
    grid: [u32; 3],
    tg: [u32; 3],
    bufs: &[(&MetalBuffer, u64)],
    bytes: &[u8],
) -> Result<()> {
    macro_rules! go {
        ($n:expr) => {{
            let mut arr = [0u8; $n];
            arr.copy_from_slice(bytes);
            cmd.dispatch(
                pipe,
                (grid[0], grid[1], grid[2]),
                (tg[0], tg[1], tg[2]),
                bufs,
                Some(&arr),
            );
        }};
    }
    match bytes.len() {
        0 => cmd.dispatch::<u32>(
            pipe,
            (grid[0], grid[1], grid[2]),
            (tg[0], tg[1], tg[2]),
            bufs,
            None,
        ),
        4 => go!(4),
        8 => go!(8),
        12 => go!(12),
        16 => go!(16),
        20 => go!(20),
        24 => go!(24),
        28 => go!(28),
        32 => go!(32),
        36 => go!(36),
        40 => go!(40),
        44 => go!(44),
        48 => go!(48),
        52 => go!(52),
        56 => go!(56),
        60 => go!(60),
        64 => go!(64),
        n => bail!("unsupported Metal scalar param byte length {n}"),
    }
    Ok(())
}

/// Returns cached `(read_mask, write_mask)` for a canonical [`KernelId`], derived directly from
/// Laminar's canonical `KernelAbi` (`canonical_written_buf_mask`).
#[inline]
pub(super) fn kernel_abi_buf_masks(id: KernelId) -> Option<(u32, u32)> {
    static CACHE: OnceLock<[Option<(u32, u32)>; KernelId::ALL.len()]> = OnceLock::new();
    let table = CACHE.get_or_init(|| {
        std::array::from_fn(|i| canonical_written_buf_mask(KernelId::ALL[i].name()))
    });
    table[id as usize]
}

impl DeviceDriver for MetalDriver {
    type Buf = MetalBuffer;
    type VisionSpan = ();

    fn caps(&self) -> DriverCaps {
        DriverCaps {
            backend_name: "generic-metal",
            max_batch_limit: MAX_GENERIC_METAL_BATCH,
            default_prefill_chunk: if self.pipes.is_metal4 {
                DEFAULT_DECODER_METAL4_PREFILL_CHUNK
            } else {
                DEFAULT_DECODER_PREFILL_CHUNK
            },
            per_slot_kv: false,
            min_storage_offset_align: 0,
            allow_gpu_nvfp4_embed: true,
            allow_nvfp4_kv: true,
            allow_none_global_nope_qk: true,
            max_gpu_attn_head_dim: 512,
            gpu_attn_exact_128: false,
            gpu_weighted_qk_norm: true,
            max_attn_splits: 32,
            graph_mode: GraphMode::None,
            max_graph_batch: 0,
            dflash_attn_grid_nq: true,
            dflash_attn_block: 32,
            dflash_gpu_selector: true,
            dflash_deferred_pack: true,
            supports_mistral5: true,
            supports_lora: true,
            min_scratch_bytes: 16,
            supports_fused_nvfp4_residual_add: true,
            require_device_zero: true,
        }
    }

    fn device_name(&self) -> String {
        self.dev.name().clone()
    }

    fn alloc_zeros(&self, bytes: usize) -> Result<Self::Buf> {
        self.dev.alloc_buffer(bytes)
    }

    fn upload_bytes(&self, bytes: &[u8]) -> Result<Self::Buf> {
        self.dev.upload_bytes(bytes)
    }

    fn load_dflash_weights(
        &self,
        index: &crate::weight_loader::ShardIndex,
        cfg: &siphon::MuseGlimmerDflashConfig,
    ) -> Result<(
        crate::linear_weights::Dflash2BaseWeights<Self::Buf>,
        Option<(Self::Buf, Self::Buf)>,
    )> {
        let shard_alloc = MetalShardAllocator::new(&self.dev, index);
        let weights = crate::weight_loader::load_dflash2_base_weights(index, &shard_alloc, cfg)?;
        let cb_shape = [cfg.vocab_size, cfg.selector_rank];
        let pred = crate::weight_loader::load_bf16_tensor(
            index,
            &shard_alloc,
            "candidate_selector.predecessor_codebook",
            &cb_shape,
        )?;
        let succ = crate::weight_loader::load_bf16_tensor(
            index,
            &shard_alloc,
            "candidate_selector.successor_codebook",
            &cb_shape,
        )?;
        Ok((weights, Some((pred, succ))))
    }

    fn copy_htod(&mut self, src: &[u8], dst: &mut Self::Buf, dst_offset: usize) -> Result<()> {
        self.flush_cmd()?;
        dst.as_bytes_mut()[dst_offset..dst_offset + src.len()].copy_from_slice(src);
        Ok(())
    }

    fn copy_dtoh(&mut self, src: &Self::Buf, src_offset: usize, dst: &mut [u8]) -> Result<()> {
        self.flush_cmd()?;
        dst.copy_from_slice(&src.as_bytes()[src_offset..src_offset + dst.len()]);
        Ok(())
    }

    fn copy_dtoh_sync(&self, src: &Self::Buf, src_offset: usize, dst: &mut [u8]) -> Result<()> {
        dst.copy_from_slice(&src.as_bytes()[src_offset..src_offset + dst.len()]);
        Ok(())
    }

    fn copy_dtod(
        &mut self,
        src: &Self::Buf,
        src_offset: usize,
        dst: &mut Self::Buf,
        dst_offset: usize,
        bytes: usize,
    ) -> Result<()> {
        let r = MetalBufRange::from_slice(BufSlice::range(src, src_offset, bytes));
        let w = MetalBufRange::from_slice(BufSlice::range(dst, dst_offset, bytes));
        self.prepare_dispatch(&[r], &[w])?;
        let cmd = self.cmd()?;
        cmd.copy_buffer(src, src_offset as u64, dst, dst_offset as u64, bytes as u64);
        Ok(())
    }

    fn zero_range(&mut self, dst: &mut Self::Buf, offset: usize, bytes: usize) -> Result<()> {
        self.flush_cmd()?;
        dst.as_bytes_mut()[offset..offset + bytes].fill(0);
        Ok(())
    }

    fn sync(&mut self) -> Result<()> {
        self.flush_cmd()
    }

    fn flush_pending_work(&mut self) -> Result<()> {
        self.flush_cmd()
    }

    fn commit_async(&mut self) -> Result<()> {
        if let Some(c) = self.active_cmd.take() {
            c.commit_async()?;
        }
        self.dirty_reads.clear();
        self.dirty_writes.clear();
        self.dirty_all = false;
        Ok(())
    }

    fn copy_htod_disjoint(
        &mut self,
        src: &[u8],
        dst: &mut Self::Buf,
        dst_offset: usize,
    ) -> Result<()> {
        // Unified-memory `StorageModeShared`: safe to write directly into a buffer not touched by
        // any in-flight async command buffer without stalling the GPU!
        dst.as_bytes_mut()[dst_offset..dst_offset + src.len()].copy_from_slice(src);
        Ok(())
    }

    fn has_kernel(&self, id: KernelId) -> bool {
        self.pipes.resolve(id).is_some()
    }

    fn launch_kernel(
        &mut self,
        id: KernelId,
        grid: [u32; 3],
        block: [u32; 3],
        _shared_mem: u32,
        args: &KernelArgs<'_, Self::Buf>,
    ) -> Result<()> {
        let mut scalar_buf = [0u8; MAX_KERNEL_SCALARS * 4];
        let bytes = args.pack_scalar_bytes(&mut scalar_buf);

        // Single-stage fused `dn_combine_fast_s16/s8_2r_{u4,u2}` handles `nt == 1 && tk >= 4 &&
        // id_dim % 32 == 0` with zero `moe_dn_tmp` allocation and zero inter-kernel barrier via
        // `select_kernel_override`, so only fall back to 2-stage `per_exp` if `w` is not 8B-aligned.
        let dn_buf_aligned8 = args.bufs().nth(1).is_some_and(|b| {
            (b.buf.as_bytes().as_ptr() as usize)
                .wrapping_add(b.offset)
                .is_multiple_of(8)
        });
        if id == KernelId::MoeInt4G128DownCombineBf16
            && args.num_bufs() == 6
            && !dn_buf_aligned8
            && self.try_launch_moe_dn_per_exp(args, bytes)?
        {
            return Ok(());
        }
        if id == KernelId::DflyLcAddArgmaxConfBf16
            && args.num_bufs() == 6
            && self.try_launch_dfly_lc_argmax_fast(args, bytes)?
        {
            return Ok(());
        }
        if id == KernelId::MlaSparseKvShareAttnSinkBf16
            && args.num_bufs() == 5
            && self.try_launch_mla_splitk_fast(args, bytes)?
        {
            return Ok(());
        }

        let mut bufs = Vec::with_capacity(args.num_bufs().min(MAX_KERNEL_BUFS));
        let mut reads = Vec::with_capacity(args.num_bufs().min(MAX_KERNEL_BUFS));
        let mut writes = Vec::with_capacity(4);
        let abi_masks = kernel_abi_buf_masks(id);
        for (i, b) in args.bufs().enumerate() {
            bufs.push((b.buf, b.offset as u64));
            if let Some((read_mask, write_mask)) = abi_masks {
                let rng = MetalBufRange::from_slice(b);
                let bit = 1u32 << i;
                if (read_mask & bit) != 0 {
                    reads.push(rng);
                }
                if (write_mask & bit) != 0 {
                    writes.push(rng);
                }
            }
        }
        if abi_masks.is_some() {
            self.prepare_dispatch(&reads, &writes)?;
        } else {
            self.barrier_all()?;
        }
        let w_addr = bufs
            .get(1)
            .map(|&(b, off)| (b.as_bytes().as_ptr() as usize).wrapping_add(off as usize));
        let w_aligned16 = w_addr.is_some_and(|a| a.is_multiple_of(16));
        let w_aligned8 = w_addr.is_some_and(|a| a.is_multiple_of(8));
        let (pipe, eff_grid, eff_block) = if let Some(ov) = self
            .pipes
            .dense_moe
            .as_ref()
            .and_then(|dm| dm.select_kernel_override(id, grid, bytes, w_aligned16, w_aligned8))
        {
            ov
        } else {
            let p = self
                .pipes
                .resolve(id)
                .with_context(|| format!("missing compiled Metal pipeline `{}`", id.name()))?;
            (p, grid, block)
        };
        let cmd = self.active_cmd.as_mut().expect("active_cmd present");
        dispatch_metal_packed_bytes(cmd, pipe, eff_grid, eff_block, &bufs, bytes)?;
        if self.op_profile.is_some() {
            let m_tag = if bytes.len() >= 4 {
                u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
            } else {
                0
            };
            let label = format!(
                "{}[p0={m_tag},g={}x{}]",
                id.name(),
                eff_grid[0],
                eff_grid[1]
            );
            self.profile_flush(&label)?;
        }
        Ok(())
    }

    fn attn_launch_geometry(
        &self,
        id: KernelId,
        n_q: usize,
        n_kv: usize,
        rows: usize,
        n_splits: u32,
    ) -> ([u32; 3], [u32; 3]) {
        let is_m4 = self.pipes.is_metal4;
        match id {
            KernelId::GqaAttnBf16 => (
                [n_kv as u32, (rows as u32).div_ceil(2), 1],
                [if is_m4 { 64 } else { 128 }, 1, 1],
            ),
            KernelId::GqaAttnBf16Splitk | KernelId::GqaAttnNvfp4Splitk => {
                let y = if is_m4 && rows >= 4 {
                    (rows as u32).div_ceil(4)
                } else {
                    rows as u32
                };
                ([n_kv as u32, y, n_splits], [128, 1, 1])
            }
            KernelId::GqaAttnBf16Batched => ([n_kv as u32, rows as u32, 1], [256, 1, 1]),
            KernelId::GqaAttnBf16BatchedSplitk | KernelId::GqaAttnNvfp4SplitkBatched => {
                ([n_kv as u32, rows as u32, n_splits], [128, 1, 1])
            }
            KernelId::GqaAttnSplitkReduce => ([n_q as u32, rows as u32, 1], [32, 1, 1]),
            _ => ([n_q as u32, rows as u32, 1], [128, 1, 1]),
        }
    }

    fn choose_attn_splits(&self, eff_kv: usize, rows: usize) -> u32 {
        choose_attn_splits_metal(eff_kv, rows)
    }

    fn linear(
        &mut self,
        x: BufSlice<'_, Self::Buf>,
        w: &LinearWeight<Self::Buf>,
        y: BufSlice<'_, Self::Buf>,
        m: usize,
        add_residual: bool,
        ctx: LinearCtx,
    ) -> Result<bool> {
        match w {
            LinearWeight::Nvfp4(nv) => self.linear_nvfp4(x, nv, y, m, add_residual, ctx),
            LinearWeight::Bf16 {
                w: buf,
                out_dim,
                in_dim,
            } => {
                self.gemm_bf16(x, BufSlice::full(buf), y, m, *out_dim, *in_dim)?;
                Ok(false)
            }
            LinearWeight::Fp8B128 {
                q,
                s,
                out_dim,
                in_dim,
            } => self.linear_fp8_b128(x, q, s, y, m, *out_dim, *in_dim),
            LinearWeight::Int4G128 {
                w_packed,
                scales,
                out_dim,
                in_dim,
            } => self.linear_int4_g128(x, w_packed, scales, y, m, *out_dim, *in_dim),
            other => bail!(
                "MetalDecoderBackend currently executes NVFP4, BF16, FP8-B128, and INT4-G128 linear weights, got {:?}",
                other.format()
            ),
        }
    }

    fn supports_relu2_sparse_colmajor(&self) -> bool {
        self.relu2_sparse_enabled && self.pipes.dense_moe.is_some()
    }

    #[expect(
        clippy::too_many_lines,
        reason = "3-stage Metal 4 ReLU2 sparse compact -> Split-K GEMV -> reduce with Bernstein hazard tracking"
    )]
    fn linear_relu2_sparse_colmajor(
        &mut self,
        x: BufSlice<'_, Self::Buf>,
        w_kn: &Self::Buf,
        int8_scales: Option<&Self::Buf>,
        y: BufSlice<'_, Self::Buf>,
        n: usize,
        k: usize,
    ) -> Result<bool> {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct SparseSplitKParams {
            n: u32,
            k: u32,
            splits: u32,
        }
        if !self.relu2_sparse_enabled || !n.is_multiple_of(4) || n < 256 || k < 256 {
            return Ok(false);
        }
        if self.pipes.dense_moe.is_none() {
            return Ok(false);
        }
        let splits = 16usize;
        let need_idx = k * 4;
        if self
            .relu2_sp_idx
            .as_ref()
            .is_none_or(|b| b.len() < need_idx)
        {
            self.relu2_sp_idx = Some(self.dev.alloc_buffer(need_idx.next_power_of_two())?);
        }
        let need_val = k * 2;
        if self
            .relu2_sp_val
            .as_ref()
            .is_none_or(|b| b.len() < need_val)
        {
            self.relu2_sp_val = Some(self.dev.alloc_buffer(need_val.next_power_of_two())?);
        }
        if self.relu2_sp_cnt.is_none() {
            self.relu2_sp_cnt = Some(self.dev.alloc_buffer(16)?);
        }
        let need_part = splits * n * 4;
        if self
            .relu2_sp_partial
            .as_ref()
            .is_none_or(|b| b.len() < need_part)
        {
            self.relu2_sp_partial = Some(self.dev.alloc_buffer(need_part.next_power_of_two())?);
        }

        let rx = MetalBufRange::from_slice(x);
        let rw = MetalBufRange::from_buf_offset(w_kn, 0);
        let wy = MetalBufRange::from_slice(y);
        let r_idx = MetalBufRange::from_buf_offset(self.relu2_sp_idx.as_ref().unwrap(), 0);
        let r_val = MetalBufRange::from_buf_offset(self.relu2_sp_val.as_ref().unwrap(), 0);
        let r_cnt = MetalBufRange::from_buf_offset(self.relu2_sp_cnt.as_ref().unwrap(), 0);
        let r_part = MetalBufRange::from_buf_offset(self.relu2_sp_partial.as_ref().unwrap(), 0);

        // Stage 1: Compact nonzero ReLU² activations (1 TG, 256 threads, zero global atomics).
        self.prepare_dispatch(&[rx], &[r_idx, r_val, r_cnt])?;
        {
            let dm = self.pipes.dense_moe.as_ref().expect("dense_moe");
            let idx_b = self.relu2_sp_idx.as_ref().unwrap();
            let val_b = self.relu2_sp_val.as_ref().unwrap();
            let cnt_b = self.relu2_sp_cnt.as_ref().unwrap();
            let cmd = self.active_cmd.as_mut().expect("active_cmd present");
            let k32 = k as u32;
            metal_dispatch(
                cmd,
                &dm.relu2_compact_nz,
                [1, 1, 1],
                [256, 1, 1],
                &[(x.buf, x.offset as u64), (idx_b, 0), (val_b, 0), (cnt_b, 0)],
                &k32,
            );
        }

        // Stage 2: Split-K Column-Major Active-K GEMV over ONLY nonzero K rows.
        let sp = SparseSplitKParams {
            n: n as u32,
            k: k as u32,
            splits: splits as u32,
        };
        self.prepare_dispatch(&[r_idx, r_val, r_cnt, rw], &[r_part])?;
        {
            let dm = self.pipes.dense_moe.as_ref().expect("dense_moe");
            let idx_b = self.relu2_sp_idx.as_ref().unwrap();
            let val_b = self.relu2_sp_val.as_ref().unwrap();
            let cnt_b = self.relu2_sp_cnt.as_ref().unwrap();
            let part_b = self.relu2_sp_partial.as_ref().unwrap();
            let pipe = if int8_scales.is_some() {
                &dm.gemv_int8_colmajor_sparse
            } else {
                &dm.gemv_bf16_colmajor_sparse
            };
            let cmd = self.active_cmd.as_mut().expect("active_cmd present");
            metal_dispatch(
                cmd,
                pipe,
                [(n as u32).div_ceil(256), splits as u32, 1],
                [64, 1, 1],
                &[(idx_b, 0), (val_b, 0), (cnt_b, 0), (w_kn, 0), (part_b, 0)],
                &sp,
            );
        }

        // Stage 3: Vectorized Split-K reduction -> BF16 (with optional per-row INT8 scale).
        if let Some(sc_b) = int8_scales {
            let r_sc = MetalBufRange::from_buf_offset(sc_b, 0);
            self.prepare_dispatch(&[r_part, r_sc], &[wy])?;
            let dm = self.pipes.dense_moe.as_ref().expect("dense_moe");
            let part_b = self.relu2_sp_partial.as_ref().unwrap();
            let cmd = self.active_cmd.as_mut().expect("active_cmd present");
            metal_dispatch(
                cmd,
                &dm.sparse_splitk_reduce_int8_bf16,
                [((n as u32) >> 2).div_ceil(128), 1, 1],
                [128, 1, 1],
                &[(part_b, 0), (sc_b, 0), (y.buf, y.offset as u64)],
                &sp,
            );
        } else {
            self.prepare_dispatch(&[r_part], &[wy])?;
            let dm = self.pipes.dense_moe.as_ref().expect("dense_moe");
            let part_b = self.relu2_sp_partial.as_ref().unwrap();
            let cmd = self.active_cmd.as_mut().expect("active_cmd present");
            metal_dispatch(
                cmd,
                &dm.sparse_splitk_reduce_bf16,
                [((n as u32) >> 2).div_ceil(128), 1, 1],
                [128, 1, 1],
                &[(part_b, 0), (y.buf, y.offset as u64)],
                &sp,
            );
        }
        Ok(true)
    }

    fn linear_nvfp4(
        &mut self,
        x: BufSlice<'_, Self::Buf>,
        w: &Nvfp4Linear<Self::Buf>,
        y: BufSlice<'_, Self::Buf>,
        m: usize,
        add_residual: bool,
        _ctx: LinearCtx,
    ) -> Result<bool> {
        let rx = MetalBufRange::from_slice(x);
        let wy = MetalBufRange::from_slice(y);
        if add_residual {
            self.prepare_dispatch(&[rx, wy], &[wy])?;
        } else {
            self.prepare_dispatch(&[rx], &[wy])?;
        }
        let nvfp4 = self
            .pipes
            .nvfp4
            .as_ref()
            .context("NVFP4 canonical pipelines compiled for NVFP4 weights")?;
        let is_m4 = self.pipes.is_metal4;
        let cmd = self.active_cmd.as_mut().expect("active_cmd present");
        dispatch_nvfp4_linear_ex_offset(
            cmd,
            nvfp4,
            is_m4,
            (x.buf, x.offset as u64),
            w,
            (y.buf, y.offset as u64),
            m,
            add_residual,
        );
        if self.op_profile.is_some() {
            let label = format!("linear_nvfp4[m={m},n={},k={}]", w.out_dim, w.in_dim);
            self.profile_flush(&label)?;
        }
        Ok(add_residual)
    }

    fn linear_qkvg(
        &mut self,
        x: BufSlice<'_, Self::Buf>,
        wq: &LinearWeight<Self::Buf>,
        wk: &LinearWeight<Self::Buf>,
        wv: &LinearWeight<Self::Buf>,
        wg: Option<&LinearWeight<Self::Buf>>,
        q_out: BufSlice<'_, Self::Buf>,
        k_out: BufSlice<'_, Self::Buf>,
        v_out: BufSlice<'_, Self::Buf>,
        g_out: BufSlice<'_, Self::Buf>,
        m: usize,
        ctx: LinearCtx,
    ) -> Result<()> {
        if let (
            true,
            LinearWeight::Nvfp4(qp),
            LinearWeight::Nvfp4(kp),
            LinearWeight::Nvfp4(vp),
            Some(LinearWeight::Nvfp4(gp)),
        ) = (self.pipes.nvfp4.is_some(), wq, wk, wv, wg)
        {
            self.prepare_dispatch(
                &[MetalBufRange::from_slice(x)],
                &[
                    MetalBufRange::from_slice(q_out),
                    MetalBufRange::from_slice(k_out),
                    MetalBufRange::from_slice(v_out),
                    MetalBufRange::from_slice(g_out),
                ],
            )?;
            let nvfp4 = self.pipes.nvfp4.as_ref().expect("nvfp4 present");
            let is_m4 = self.pipes.is_metal4;
            let cmd = self.active_cmd.as_mut().expect("active_cmd present");
            dispatch_nvfp4_qkvg(
                cmd, nvfp4, is_m4, x.buf, qp, kp, vp, gp, q_out.buf, k_out.buf, v_out.buf,
                g_out.buf, m,
            );
            return Ok(());
        }
        let _ = self.linear(x, wq, q_out, m, false, ctx)?;
        let _ = self.linear(x, wk, k_out, m, false, ctx)?;
        let _ = self.linear(x, wv, v_out, m, false, ctx)?;
        if let Some(w_gate) = wg {
            let _ = self.linear(x, w_gate, g_out, m, false, ctx)?;
        }
        Ok(())
    }

    fn linear_nvfp4_qkv(
        &mut self,
        x: BufSlice<'_, Self::Buf>,
        wq: &Nvfp4Linear<Self::Buf>,
        wk: &Nvfp4Linear<Self::Buf>,
        wv: &Nvfp4Linear<Self::Buf>,
        q_out: BufSlice<'_, Self::Buf>,
        k_out: BufSlice<'_, Self::Buf>,
        v_out: BufSlice<'_, Self::Buf>,
        m: usize,
        ctx: LinearCtx,
    ) -> Result<()> {
        let is_m4 = self.pipes.is_metal4;
        // For M=1..=8 (e.g. DFlash/DFly2.1 block=8) with zero offsets, 3 concurrent ALU/Split-K
        // dispatches (zero barrier between disjoint Q/K/V outputs on Metal 4) beat `gemm_nvfp4_qkvg`.
        if is_m4
            && self.pipes.nvfp4.is_some()
            && (1..=8).contains(&m)
            && x.offset == 0
            && q_out.offset == 0
            && k_out.offset == 0
            && v_out.offset == 0
            && wq.in_dim.is_multiple_of(16)
        {
            let _ = self.linear_nvfp4(x, wq, q_out, m, false, ctx)?;
            let _ = self.linear_nvfp4(x, wk, k_out, m, false, ctx)?;
            let _ = self.linear_nvfp4(x, wv, v_out, m, false, ctx)?;
            return Ok(());
        }
        self.prepare_dispatch(
            &[MetalBufRange::from_slice(x)],
            &[
                MetalBufRange::from_slice(q_out),
                MetalBufRange::from_slice(k_out),
                MetalBufRange::from_slice(v_out),
            ],
        )?;
        let nvfp4 = self
            .pipes
            .nvfp4
            .as_ref()
            .context("NVFP4 canonical pipelines compiled for QKV")?;
        let cmd = self.active_cmd.as_mut().expect("active_cmd present");
        let (n_q, n_kv) = (wq.out_dim as u32, wk.out_dim as u32);
        let (grid_x, tg_x) = if is_m4 {
            (n_q.div_ceil(16) + n_kv.div_ceil(16) * 2, 256)
        } else {
            ((n_q + n_kv * 2).div_ceil(32), 128)
        };
        metal_dispatch(
            cmd,
            &nvfp4.gemm_nvfp4_qkvg,
            [grid_x, (m as u32).div_ceil(16), 1],
            [tg_x, 1, 1],
            &[
                (x.buf, x.offset as u64),
                (&wq.w_u8, 0),
                (&wq.sc_u8, 0),
                (&wk.w_u8, 0),
                (&wk.sc_u8, 0),
                (&wv.w_u8, 0),
                (&wv.sc_u8, 0),
                (&wq.w_u8, 0),
                (&wq.sc_u8, 0),
                (q_out.buf, q_out.offset as u64),
                (k_out.buf, k_out.offset as u64),
                (v_out.buf, v_out.offset as u64),
                (q_out.buf, q_out.offset as u64),
            ],
            &GemmQkvgParams {
                gs2_q: wq.gs2,
                gs2_k: wk.gs2,
                gs2_v: wv.gs2,
                gs2_g: wq.gs2,
                m: m as u32,
                n_q,
                n_kv,
                k: wq.in_dim as u32,
            },
        );
        Ok(())
    }

    fn linear_nvfp4_gate_up_swiglu(
        &mut self,
        x: BufSlice<'_, Self::Buf>,
        w_gate: &Nvfp4Linear<Self::Buf>,
        w_up: &Nvfp4Linear<Self::Buf>,
        out: BufSlice<'_, Self::Buf>,
        m: usize,
        _ctx: LinearCtx,
    ) -> Result<bool> {
        if self.pipes.nvfp4.is_none() {
            return Ok(false);
        }
        self.prepare_dispatch(
            &[MetalBufRange::from_slice(x)],
            &[MetalBufRange::from_slice(out)],
        )?;
        let nvfp4 = self.pipes.nvfp4.as_ref().expect("nvfp4 present");
        let is_m4 = self.pipes.is_metal4;
        let cmd = self.active_cmd.as_mut().expect("active_cmd present");
        dispatch_nvfp4_gate_up_swiglu(cmd, nvfp4, is_m4, x.buf, w_gate, w_up, out.buf, m);
        Ok(true)
    }

    fn lm_head_nvfp4_f32(
        &mut self,
        x: BufSlice<'_, Self::Buf>,
        w: &Nvfp4Linear<Self::Buf>,
        logits_f32: BufSlice<'_, Self::Buf>,
        m: usize,
        vocab: usize,
        hidden: usize,
        out_mul: f32,
        softcap: f32,
        _ctx: LinearCtx,
    ) -> Result<()> {
        self.prepare_dispatch(
            &[MetalBufRange::from_slice(x)],
            &[MetalBufRange::from_slice(logits_f32)],
        )?;
        let nvfp4 = self
            .pipes
            .nvfp4
            .as_ref()
            .context("NVFP4 canonical pipelines compiled for NVFP4 lm_head")?;
        let is_m4 = self.pipes.is_metal4;
        let cmd = self.active_cmd.as_mut().expect("active_cmd present");
        dispatch_nvfp4_lm_head_offset(
            cmd,
            nvfp4,
            is_m4,
            (x.buf, x.offset as u64),
            w,
            (logits_f32.buf, logits_f32.offset as u64),
            m,
            vocab,
            hidden,
            out_mul,
            softcap,
        );
        if self.op_profile.is_some() {
            let label = format!("lm_head_nvfp4[m={m},v={vocab},k={hidden}]");
            self.profile_flush(&label)?;
        }
        Ok(())
    }

    #[expect(
        clippy::many_single_char_names,
        reason = "standard BLAS GEMM dimensions (x, w, y, m, n, k)"
    )]
    fn gemm_bf16_small_n(
        &mut self,
        x: BufSlice<'_, Self::Buf>,
        w: BufSlice<'_, Self::Buf>,
        y: BufSlice<'_, Self::Buf>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        self.prepare_dispatch(
            &[MetalBufRange::from_slice(x), MetalBufRange::from_slice(w)],
            &[MetalBufRange::from_slice(y)],
        )?;
        let cmd = self.active_cmd.as_mut().expect("active_cmd present");
        let bufs = [
            (x.buf, x.offset as u64),
            (w.buf, w.offset as u64),
            (y.buf, y.offset as u64),
        ];
        let params = GemmBf16Params {
            m: m as u32,
            n: n as u32,
            k: k as u32,
        };
        if let Some((pipe, grid)) = self
            .pipes
            .dense_bf16
            .as_ref()
            .or_else(|| self.pipes.dense_moe.as_ref().map(|dm| &dm.bf16))
            .and_then(|bf16| bf16.select_bf16(m, n, k))
        {
            metal_dispatch(cmd, pipe, grid, [128, 1, 1], &bufs, &params);
            if self.op_profile.is_some() {
                self.profile_flush(&format!("gemm_bf16_fast[m={m},{n}x{k}]"))?;
            }
            return Ok(());
        }
        if let Some(ref df) = self.pipes.dflash
            && m > 1
            && m <= 16
            && n <= 2048
            && k >= 1024
        {
            metal_dispatch(
                cmd,
                &df.gemm_bf16_small_n,
                [(n as u32).div_ceil(4), (m as u32).div_ceil(2), 1],
                [256, 1, 1],
                &bufs,
                &params,
            );
            return Ok(());
        }
        let gemm = self
            .pipes
            .gemm_bf16
            .as_ref()
            .or_else(|| self.pipes.dflash.as_ref().map(|d| &d.gemm_bf16))
            .context("BF16 canonical GEMM pipeline compiled")?;
        let (grid_x, grid_y) = if m == 1 {
            ((n as u32).div_ceil(4), 1)
        } else if m <= 16 && n <= 512 && k >= 1024 {
            (n as u32, m as u32)
        } else {
            ((n as u32).div_ceil(32), (m as u32).div_ceil(16))
        };
        metal_dispatch(cmd, gemm, [grid_x, grid_y, 1], [128, 1, 1], &bufs, &params);
        Ok(())
    }

    #[expect(
        clippy::many_single_char_names,
        reason = "standard BLAS GEMM dimensions (x, w, y, m, n, k)"
    )]
    fn gemm_bf16(
        &mut self,
        x: BufSlice<'_, Self::Buf>,
        w: BufSlice<'_, Self::Buf>,
        y: BufSlice<'_, Self::Buf>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        self.prepare_dispatch(
            &[MetalBufRange::from_slice(x), MetalBufRange::from_slice(w)],
            &[MetalBufRange::from_slice(y)],
        )?;
        if let Some((pipe, grid)) = self
            .pipes
            .dense_bf16
            .as_ref()
            .or_else(|| self.pipes.dense_moe.as_ref().map(|dm| &dm.bf16))
            .and_then(|bf16| bf16.select_bf16(m, n, k))
        {
            let cmd = self.active_cmd.as_mut().expect("active_cmd present");
            metal_dispatch(
                cmd,
                pipe,
                grid,
                [128, 1, 1],
                &[
                    (x.buf, x.offset as u64),
                    (w.buf, w.offset as u64),
                    (y.buf, y.offset as u64),
                ],
                &GemmBf16Params {
                    m: m as u32,
                    n: n as u32,
                    k: k as u32,
                },
            );
            if self.op_profile.is_some() {
                let label = format!("gemm_bf16[m={m},n={n},k={k}]");
                self.profile_flush(&label)?;
            }
            return Ok(());
        }
        let gemm = self
            .pipes
            .gemm_bf16
            .as_ref()
            .or_else(|| self.pipes.dflash.as_ref().map(|d| &d.gemm_bf16))
            .context("BF16 canonical GEMM pipeline compiled")?;
        let small = self.pipes.dflash.as_ref().map(|d| &d.gemm_bf16_small_n);
        let cmd = self.active_cmd.as_mut().expect("active_cmd present");
        if x.offset == 0 && w.offset == 0 && y.offset == 0 {
            dispatch_bf16_gemm(cmd, gemm, small, x.buf, w.buf, y.buf, m, n, k);
        } else {
            let (grid_x, grid_y) = if m == 1 {
                ((n as u32).div_ceil(4), 1)
            } else if m <= 16 && n <= 512 && k >= 1024 {
                (n as u32, m as u32)
            } else {
                ((n as u32).div_ceil(32), (m as u32).div_ceil(16))
            };
            metal_dispatch(
                cmd,
                gemm,
                [grid_x, grid_y, 1],
                [128, 1, 1],
                &[
                    (x.buf, x.offset as u64),
                    (w.buf, w.offset as u64),
                    (y.buf, y.offset as u64),
                ],
                &GemmBf16Params {
                    m: m as u32,
                    n: n as u32,
                    k: k as u32,
                },
            );
        }
        if self.op_profile.is_some() {
            let label = format!("gemm_bf16[m={m},n={n},k={k}]");
            self.profile_flush(&label)?;
        }
        Ok(())
    }

    fn try_launch_rmsnorm_add_inplace(
        &mut self,
        x: BufSlice<'_, Self::Buf>,
        w: &Self::Buf,
        residual: BufSlice<'_, Self::Buf>,
        eps: f32,
        dim: usize,
        rows: usize,
        plus_one: u32,
    ) -> Result<bool> {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct RmsNormAddInplaceParams {
            eps: f32,
            dim: u32,
            rows: u32,
            plus_one: u32,
        }
        if self.pipes.dense_moe.is_none() || dim == 0 || !dim.is_multiple_of(4) || rows == 0 {
            return Ok(false);
        }
        let rx = MetalBufRange::from_slice(x);
        let rw = MetalBufRange::from_buf_offset(w, 0);
        let wr = MetalBufRange::from_slice(residual);
        self.prepare_dispatch(&[rx, rw, wr], &[wr])?;
        let dm = self.pipes.dense_moe.as_ref().expect("dense_moe present");
        let cmd = self.active_cmd.as_mut().expect("active_cmd present");
        metal_dispatch(
            cmd,
            &dm.rmsnorm_add_inplace_bf4,
            [rows as u32, 1, 1],
            [128, 1, 1],
            &[
                (x.buf, x.offset as u64),
                (w, 0),
                (residual.buf, residual.offset as u64),
            ],
            &RmsNormAddInplaceParams {
                eps,
                dim: dim as u32,
                rows: rows as u32,
                plus_one,
            },
        );
        if self.op_profile.is_some() {
            self.profile_flush(&format!("rmsnorm_add_inplace[r={rows},d={dim}]"))?;
        }
        Ok(true)
    }

    fn supports_ihc_add_rhs(&self) -> bool {
        self.pipes.dense_moe.is_some()
    }

    #[expect(
        clippy::too_many_lines,
        clippy::similar_names,
        reason = "dispatches 2-stage split-8 (M<=8) or single-TG (M>8) fused Add+iHC+RMSNorm with Bernstein hazard tracking and short buffer-range aliases"
    )]
    fn try_launch_ihc_post_inject_pre_mix_rmsnorm(
        &mut self,
        streams: &Self::Buf,
        block_out: &Self::Buf,
        prev_post: &Self::Buf,
        fn_w: &Self::Buf,
        base: &Self::Buf,
        scale: &Self::Buf,
        out_hidden: &Self::Buf,
        out_post: &Self::Buf,
        norm_w: &Self::Buf,
        out_normed: &Self::Buf,
        post_norm: Option<(&Self::Buf, f32, u32)>,
        add_rhs: Option<&Self::Buf>,
        n_tokens: usize,
        num_streams: usize,
        dim: usize,
        rms_eps: f32,
        hc_eps: f32,
        hc_mag: f32,
        norm_eps: f32,
        plus_one: u32,
    ) -> Result<bool> {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct IhcFusedRmsNormParams {
            n_tokens: u32,
            num_streams: u32,
            dim: u32,
            rms_eps: f32,
            hc_eps: f32,
            hc_mag: f32,
            norm_eps: f32,
            plus_one: u32,
            n_splits: u32,
            post_eps: f32,
            post_plus_one: u32,
            has_post_norm: u32,
        }
        if self.pipes.dense_moe.is_none()
            || num_streams != 4
            || dim == 0
            || !dim.is_multiple_of(4)
            || n_tokens == 0
        {
            return Ok(false);
        }
        let (post_norm_w, post_eps, post_plus_one, has_post_norm) = match post_norm {
            Some((w, eps, p1)) => (w, eps, p1, 1u32),
            None => (norm_w, 1e-6f32, 0u32, 0u32),
        };
        let r_st = MetalBufRange::from_buf_offset(streams, 0);
        let r_bo = MetalBufRange::from_buf_offset(block_out, 0);
        let r_pp = MetalBufRange::from_buf_offset(prev_post, 0);
        let r_fw = MetalBufRange::from_buf_offset(fn_w, 0);
        let r_ba = MetalBufRange::from_buf_offset(base, 0);
        let r_sc = MetalBufRange::from_buf_offset(scale, 0);
        let r_nw = MetalBufRange::from_buf_offset(norm_w, 0);
        let r_pnw = MetalBufRange::from_buf_offset(post_norm_w, 0);
        let w_oh = MetalBufRange::from_buf_offset(out_hidden, 0);
        let w_op = MetalBufRange::from_buf_offset(out_post, 0);
        let w_on = MetalBufRange::from_buf_offset(out_normed, 0);

        if n_tokens <= 8 {
            let n_splits = 8usize;
            let need_bytes = n_tokens * n_splits * 9 * size_of::<f32>();
            if self
                .ihc_fused_scratch
                .as_ref()
                .is_none_or(|b| b.len() < need_bytes)
            {
                self.ihc_fused_scratch = Some(self.dev.alloc_buffer(need_bytes.max(4096))?);
            }
            let w_part = {
                let sc = self.ihc_fused_scratch.as_ref().expect("scratch allocated");
                MetalBufRange::from_buf_offset(sc, 0)
            };
            let params = IhcFusedRmsNormParams {
                n_tokens: n_tokens as u32,
                num_streams: 4,
                dim: dim as u32,
                rms_eps,
                hc_eps,
                hc_mag,
                norm_eps,
                plus_one,
                n_splits: n_splits as u32,
                post_eps,
                post_plus_one,
                has_post_norm,
            };
            if let Some(rhs) = add_rhs {
                let r_add = MetalBufRange::from_buf_offset(rhs, 0);
                self.prepare_dispatch(&[r_st, r_bo, r_pp, r_fw, r_pnw, r_add], &[r_st, w_part])?;
                let dm = self.pipes.dense_moe.as_ref().expect("dense_moe present");
                let sc = self.ihc_fused_scratch.as_ref().expect("scratch present");
                let cmd = self.active_cmd.as_mut().expect("active_cmd present");
                metal_dispatch(
                    cmd,
                    &dm.ihc_fused_add_rmsnorm_s1,
                    [n_splits as u32, n_tokens as u32, 1],
                    [128, 1, 1],
                    &[
                        (streams, 0),
                        (block_out, 0),
                        (prev_post, 0),
                        (fn_w, 0),
                        (sc, 0),
                        (post_norm_w, 0),
                        (rhs, 0),
                    ],
                    &params,
                );
            } else {
                self.prepare_dispatch(&[r_st, r_bo, r_pp, r_fw, r_pnw], &[r_st, w_part])?;
                let dm = self.pipes.dense_moe.as_ref().expect("dense_moe present");
                let sc = self.ihc_fused_scratch.as_ref().expect("scratch present");
                let cmd = self.active_cmd.as_mut().expect("active_cmd present");
                metal_dispatch(
                    cmd,
                    &dm.ihc_fused_rmsnorm_s1,
                    [n_splits as u32, n_tokens as u32, 1],
                    [128, 1, 1],
                    &[
                        (streams, 0),
                        (block_out, 0),
                        (prev_post, 0),
                        (fn_w, 0),
                        (sc, 0),
                        (post_norm_w, 0),
                    ],
                    &params,
                );
            }
            self.prepare_dispatch(&[r_st, w_part, r_ba, r_sc, r_nw], &[w_oh, w_op, w_on])?;
            {
                let dm = self.pipes.dense_moe.as_ref().expect("dense_moe present");
                let sc = self.ihc_fused_scratch.as_ref().expect("scratch present");
                let cmd = self.active_cmd.as_mut().expect("active_cmd present");
                let s2_pipe = if add_rhs.is_some() {
                    &dm.ihc_fused_add_rmsnorm_s2
                } else {
                    &dm.ihc_fused_rmsnorm_s2
                };
                metal_dispatch(
                    cmd,
                    s2_pipe,
                    [n_tokens as u32, 1, 1],
                    [256, 1, 1],
                    &[
                        (streams, 0),
                        (sc, 0),
                        (base, 0),
                        (scale, 0),
                        (out_hidden, 0),
                        (out_post, 0),
                        (norm_w, 0),
                        (out_normed, 0),
                    ],
                    &params,
                );
            }
        } else {
            let params = IhcFusedRmsNormParams {
                n_tokens: n_tokens as u32,
                num_streams: 4,
                dim: dim as u32,
                rms_eps,
                hc_eps,
                hc_mag,
                norm_eps,
                plus_one,
                n_splits: 1,
                post_eps,
                post_plus_one,
                has_post_norm,
            };
            if let Some(rhs) = add_rhs {
                let r_add = MetalBufRange::from_buf_offset(rhs, 0);
                self.prepare_dispatch(
                    &[r_st, r_bo, r_pp, r_fw, r_ba, r_sc, r_nw, r_pnw, r_add],
                    &[r_st, w_oh, w_op, w_on],
                )?;
                let dm = self.pipes.dense_moe.as_ref().expect("dense_moe present");
                let cmd = self.active_cmd.as_mut().expect("active_cmd present");
                metal_dispatch(
                    cmd,
                    &dm.ihc_fused_add_rmsnorm,
                    [n_tokens as u32, 1, 1],
                    [512, 1, 1],
                    &[
                        (streams, 0),
                        (block_out, 0),
                        (prev_post, 0),
                        (fn_w, 0),
                        (base, 0),
                        (scale, 0),
                        (out_hidden, 0),
                        (out_post, 0),
                        (norm_w, 0),
                        (out_normed, 0),
                        (post_norm_w, 0),
                        (rhs, 0),
                    ],
                    &params,
                );
            } else {
                self.prepare_dispatch(
                    &[r_st, r_bo, r_pp, r_fw, r_ba, r_sc, r_nw, r_pnw],
                    &[r_st, w_oh, w_op, w_on],
                )?;
                let dm = self.pipes.dense_moe.as_ref().expect("dense_moe present");
                let cmd = self.active_cmd.as_mut().expect("active_cmd present");
                metal_dispatch(
                    cmd,
                    &dm.ihc_fused_rmsnorm,
                    [n_tokens as u32, 1, 1],
                    [512, 1, 1],
                    &[
                        (streams, 0),
                        (block_out, 0),
                        (prev_post, 0),
                        (fn_w, 0),
                        (base, 0),
                        (scale, 0),
                        (out_hidden, 0),
                        (out_post, 0),
                        (norm_w, 0),
                        (out_normed, 0),
                        (post_norm_w, 0),
                    ],
                    &params,
                );
            }
        }
        if self.op_profile.is_some() {
            let tag = if add_rhs.is_some() {
                "ihc_fused_add_rmsnorm"
            } else {
                "ihc_fused_rmsnorm"
            };
            self.profile_flush(&format!("{tag}[m={n_tokens}]"))?;
        }
        Ok(true)
    }

    fn try_launch_indexer_rmsnorm_tok_k_append(
        &mut self,
        x_bf16: &Self::Buf,
        norm_w_bf16: &Self::Buf,
        tok_k_out_f32: &Self::Buf,
        n_toks: usize,
        head_dim: usize,
        dst_pos0: usize,
        eps: f32,
    ) -> Result<bool> {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct IndexerRmsNormTokKAppendParams {
            n_toks: u32,
            head_dim: u32,
            dst_pos0: u32,
            eps: f32,
        }
        if self.pipes.dense_moe.is_none()
            || n_toks == 0
            || head_dim == 0
            || !head_dim.is_multiple_of(4)
        {
            return Ok(false);
        }
        let r_x = MetalBufRange::from_buf_offset(x_bf16, 0);
        let r_w = MetalBufRange::from_buf_offset(norm_w_bf16, 0);
        let w_out = MetalBufRange::from_buf_offset(tok_k_out_f32, 0);
        self.prepare_dispatch(&[r_x, r_w], &[w_out])?;
        let params = IndexerRmsNormTokKAppendParams {
            n_toks: n_toks as u32,
            head_dim: head_dim as u32,
            dst_pos0: dst_pos0 as u32,
            eps,
        };
        let dm = self.pipes.dense_moe.as_ref().expect("dense_moe present");
        let cmd = self.active_cmd.as_mut().expect("active_cmd present");
        metal_dispatch(
            cmd,
            &dm.idx_rmsnorm_tok_k_append_fast,
            [n_toks as u32, 1, 1],
            [32, 1, 1],
            &[(x_bf16, 0), (norm_w_bf16, 0), (tok_k_out_f32, 0)],
            &params,
        );
        if self.op_profile.is_some() {
            self.profile_flush(&format!("idx_rmsnorm_tok_k_append[m={n_toks}]"))?;
        }
        Ok(true)
    }

    fn mistral5_wide_residual(&mut self, args: WideResidualArgs<'_, Self::Buf>) -> Result<()> {
        self.barrier_all()?;
        let ml5 = self
            .ml5
            .as_ref()
            .context("wide-residual layer requires Mistral5MetalOps")?;
        let cmd = self.active_cmd.as_mut().expect("active_cmd present");
        ml5.encode_wide_residual(
            cmd,
            args.streams,
            0,
            args.sub_out1,
            args.sub_out2,
            args.norm1_w,
            args.out1,
            args.norm2_w,
            args.out2,
            args.num_tokens,
            args.dim,
            args.num_streams,
            args.flags,
            args.eps,
            args.max_forget,
            args.write_logit,
            args.retention_logit,
            args.read1_logit,
            args.read2_logit,
        );
        Ok(())
    }

    fn mistral5_clamped_relu2_inplace(
        &mut self,
        buf: &Self::Buf,
        n_elems: u32,
        clamp_scale: f32,
    ) -> Result<()> {
        self.barrier_all()?;
        let ml5 = self
            .ml5
            .as_ref()
            .context("clamped ReLU² requires Mistral5MetalOps")?;
        let cmd = self.active_cmd.as_mut().expect("active_cmd present");
        ml5.encode_clamped_relu2_inplace(cmd, buf, n_elems, clamp_scale);
        Ok(())
    }

    fn mistral5_gdp_slice(&mut self, args: GdpSliceArgs<'_, Self::Buf>) -> Result<()> {
        self.barrier_all()?;
        let ml5 = self
            .ml5
            .as_ref()
            .context("GDP mixer requires Mistral5MetalOps")?;
        let cmd = self.active_cmd.as_mut().expect("active_cmd present");
        ml5.encode_gdp_slice(
            cmd,
            args.qkv_buf,
            args.qkv_off as u64,
            args.db_buf,
            args.db_off as u64,
            args.conv_w,
            args.a_log,
            args.dt_bias,
            args.o_norm_w,
            args.conv_state,
            args.conv_state_off as u64,
            args.ssm_state,
            args.ssm_state_off as u64,
            args.out_buf,
            args.out_off as u64,
            args.num_tokens,
            args.n_v_heads,
            args.qk_head_dim,
            args.v_head_dim,
            args.num_householder,
            args.conv_dim,
            args.qkv_stride,
            args.db_stride,
            args.eps,
        );
        Ok(())
    }

    fn mistral5_layernorm(
        &mut self,
        x: &Self::Buf,
        w: &Self::Buf,
        b: &Self::Buf,
        y: &Self::Buf,
        num_tokens: u32,
        dim: u32,
        eps: f32,
    ) -> Result<()> {
        self.barrier_all()?;
        let ml5 = self
            .ml5
            .as_ref()
            .context("DSA layernorm requires Mistral5MetalOps")?;
        let cmd = self.active_cmd.as_mut().expect("active_cmd present");
        ml5.encode_layernorm(cmd, x, 0, w, b, y, 0, num_tokens, dim, eps);
        Ok(())
    }

    fn mistral5_dsa_slice(&mut self, args: DsaSliceArgs<'_, Self::Buf>) -> Result<()> {
        self.barrier_all()?;
        let ml5 = self
            .ml5
            .as_ref()
            .context("DSA mixer requires Mistral5MetalOps")?;
        let cmd = self.active_cmd.as_mut().expect("active_cmd present");
        ml5.encode_dsa_kv_append(
            cmd,
            args.qkv_buf,
            args.qkv_off as u64,
            args.kv_k,
            args.kv_base as u64,
            args.kv_v,
            args.kv_base as u64,
            args.num_tokens,
            args.pos0,
            args.head_dim,
            args.qkv_stride,
            args.q_w,
            args.q_w + args.kv_w,
        );
        cmd.memory_barrier();
        if let (
            Some((idx_q, idx_q_off)),
            Some((idx_kw, idx_kw_off)),
            Some(kn_w),
            Some(kn_b),
            Some((idx_k, idx_k_base)),
            Some(idx_scores),
        ) = (
            args.idx_q,
            args.idx_kw,
            args.idx_k_norm_w,
            args.idx_k_norm_b,
            args.idx_k_cache,
            args.idx_scores,
        ) {
            ml5.encode_dsa_idx_k_append(
                cmd,
                idx_kw,
                idx_kw_off as u64,
                kn_w,
                kn_b,
                idx_k,
                idx_k_base as u64,
                args.num_tokens,
                args.pos0,
                args.idx_dim,
                args.kw_stride,
                1e-6,
            );
            cmd.memory_barrier();
            if args.pos0 + args.num_tokens > args.top_k {
                ml5.encode_dsa_indexer_topk(
                    cmd,
                    idx_q,
                    idx_q_off as u64,
                    idx_kw,
                    idx_kw_off as u64,
                    idx_k,
                    idx_k_base as u64,
                    idx_scores,
                    args.topk_buf,
                    args.topk_off as u64,
                    args.num_tokens,
                    args.pos0,
                    args.idx_heads,
                    args.idx_dim,
                    args.top_k,
                    args.capacity,
                );
                cmd.memory_barrier();
            }
        }
        ml5.encode_dsa_mqa_attention(
            cmd,
            args.qkv_buf,
            args.qkv_off as u64,
            args.kv_k,
            args.kv_base as u64,
            args.kv_v,
            args.kv_base as u64,
            args.topk_buf,
            args.topk_off as u64,
            args.out_buf,
            args.out_off as u64,
            args.num_tokens,
            args.pos0,
            args.n_q,
            args.head_dim,
            args.qkv_stride,
            args.eff_topk,
        );
        Ok(())
    }

    fn mistral5_moe_nvfp4_w1_clamped(
        &mut self,
        x: &Self::Buf,
        topk_ids: &Self::Buf,
        w_u8: &Self::Buf,
        sc_u8: &Self::Buf,
        out: &Self::Buf,
        num_tokens: u32,
        topk: u32,
        latent_dim: u32,
        hidden_dim: u32,
        global_scale: f32,
        clamp_scale: f32,
    ) -> Result<()> {
        self.barrier_all()?;
        let ml5 = self
            .ml5
            .as_ref()
            .context("clamped NVFP4 MoE requires Mistral5MetalOps")?;
        let cmd = self.active_cmd.as_mut().expect("active_cmd present");
        ml5.encode_moe_nvfp4_w1_clamped(
            cmd,
            x,
            topk_ids,
            w_u8,
            sc_u8,
            out,
            num_tokens,
            topk,
            latent_dim,
            hidden_dim,
            global_scale,
            clamp_scale,
        );
        Ok(())
    }

    fn supports_dosa_compressed_f32(&self) -> bool {
        true
    }

    fn dosa_compressed_indexer_f32(
        &mut self,
        q_f32: BufSlice<'_, Self::Buf>,
        k_grp_f32: BufSlice<'_, Self::Buf>,
        w_f32: BufSlice<'_, Self::Buf>,
        out_group_ids: BufSlice<'_, Self::Buf>,
        seq_len: usize,
        n_heads: usize,
        head_dim: usize,
        n_groups: usize,
        start_pos: usize,
        kpool: usize,
        prior_group_budget: usize,
        weights_scale: f32,
        cfg: &crate::dosa_indexer::DosaIndexerConfig,
    ) -> Result<()> {
        if self.dosa.is_none() {
            let kernels = crate::dosa_indexer::metal::MetalDosaIndexerKernels::compile(&self.dev)?;
            let scratch = crate::dosa_indexer::metal::MetalDosaScratch::empty(&self.dev)?;
            self.dosa = Some((kernels, scratch));
        }
        let (_kernels, scratch) = self.dosa.as_mut().expect("dosa initialized");
        scratch.ensure(
            &self.dev,
            seq_len,
            head_dim,
            n_groups,
            prior_group_budget,
            cfg,
        )?;
        self.barrier_all()?;
        let (kernels, scratch) = self.dosa.as_mut().expect("dosa initialized");
        let cmd = self.active_cmd.as_mut().expect("active_cmd present");
        kernels.dispatch_compressed_f32(
            cmd,
            scratch,
            (q_f32.buf, q_f32.offset as u64),
            (k_grp_f32.buf, k_grp_f32.offset as u64),
            (w_f32.buf, w_f32.offset as u64),
            (out_group_ids.buf, out_group_ids.offset as u64),
            seq_len,
            n_heads,
            head_dim,
            n_groups,
            start_pos,
            kpool,
            prior_group_budget,
            weights_scale,
            cfg,
        );
        cmd.memory_barrier();
        Ok(())
    }
}
