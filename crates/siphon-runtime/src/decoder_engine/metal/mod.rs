//! Apple Silicon Metal [`DeviceDriver`] adapter for [`super::unified::LaminarDecoderBackend`].
//!
//! All layer orchestration, KV cache management, LoRA FuseSpec deltas, and `DFlash-2` speculative
//! drafting live in [`super::unified`], [`super::unified_layers`], and [`super::dflash_unified`].
//! This module implements only the thin Metal hardware driver (`MetalDriver`):
//! - Canonical MSL / Metal 4 pipeline compilation & `SIPHON_METAL_JIT_DIR` hot-swapping
//!   ([`pipelines`]),
//! - Lazy single-command-buffer batching (`MetalCmdEncoder`) & Bernstein hazard tracking,
//! - Zero-copy unified-memory buffer transfers (`MetalBuffer`),
//! - Metal 4 / MSL 3.1 NVFP4 + BF16 GEMM/GEMV/fused-add fast paths ([`driver_ops`]),
//! - Optional `Mistral5MetalOps` hook.

mod driver_ops;
mod pipelines;

use std::{collections::BTreeMap, path::Path, time::Instant};

use anyhow::Result;
use siphon::DecoderArchSpec;

pub(super) use self::pipelines::{MetalJitOverrides, compile_metal_pso_batch};
use self::{driver_ops::dispatch_metal_packed_bytes, pipelines::GenericMetalPipelines};
use super::{
    DecoderLoadOptions, GenericDecoderEngine,
    driver::{BufSlice, KernelArgs},
    mistral5_metal::Mistral5MetalOps,
    unified::{LaminarDecoderBackend, load_stage_checkpoint},
};
use crate::metal::{MetalBuffer, MetalCmdEncoder, MetalDevice, device::MetalShardAllocator};

/// Maximum concurrent request slots supported by [`MetalDecoderBackend`].
pub const MAX_GENERIC_METAL_BATCH: usize = 16;

/// Default prefill chunk size on Apple10+ Metal 4 Neural Accelerators for [`MetalDecoderBackend`].
pub const DEFAULT_DECODER_METAL4_PREFILL_CHUNK: usize = 1024;

/// Half-open virtual byte range `[start, end)` inside a shared `MetalBuffer`, used for exact
/// Bernstein-condition (`RAW`/`WAR`/`WAW`) hazard tracking on concurrent Metal 4 command encoders.
#[derive(Clone, Copy)]
pub(super) struct MetalBufRange {
    start: usize,
    end: usize,
}

impl MetalBufRange {
    #[inline]
    pub(super) fn from_slice(s: BufSlice<'_, MetalBuffer>) -> Self {
        let base = s.buf.as_bytes().as_ptr() as usize;
        let start = base.saturating_add(s.offset);
        let len = s
            .len
            .unwrap_or_else(|| s.buf.len().saturating_sub(s.offset));
        Self {
            start,
            end: start.saturating_add(len),
        }
    }

    #[inline]
    pub(super) fn from_buf_offset(buf: &MetalBuffer, offset: u64) -> Self {
        let base = buf.as_bytes().as_ptr() as usize;
        let off = usize::try_from(offset).unwrap_or(0);
        Self {
            start: base.saturating_add(off),
            end: base.saturating_add(buf.len()),
        }
    }

    #[inline]
    const fn overlaps(self, other: Self) -> bool {
        self.start < other.end && other.start < self.end
    }
}

/// Thin Apple Silicon Metal [`DeviceDriver`] owning pipelines and the active command encoder.
pub struct MetalDriver {
    pub(super) dev: MetalDevice,
    pipes: GenericMetalPipelines,
    pub(super) ml5: Option<Mistral5MetalOps>,
    pub(super) dosa: Option<(
        crate::dosa_indexer::metal::MetalDosaIndexerKernels,
        crate::dosa_indexer::metal::MetalDosaScratch,
    )>,
    pub(super) active_cmd: Option<MetalCmdEncoder>,
    pub(super) use_concurrent: bool,
    pub(super) dirty_reads: Vec<MetalBufRange>,
    pub(super) dirty_writes: Vec<MetalBufRange>,
    pub(super) dirty_all: bool,
    pub(super) moe_dn_tmp: Option<MetalBuffer>,
    pub(super) ihc_fused_scratch: Option<MetalBuffer>,
    pub(super) mla_splitk_part_o: Option<MetalBuffer>,
    pub(super) mla_splitk_part_ml: Option<MetalBuffer>,
    pub(super) lc_argmax_part_v: Option<MetalBuffer>,
    pub(super) lc_argmax_part_i: Option<MetalBuffer>,
    pub(super) relu2_sparse_enabled: bool,
    pub(super) relu2_sp_idx: Option<MetalBuffer>,
    pub(super) relu2_sp_val: Option<MetalBuffer>,
    pub(super) relu2_sp_cnt: Option<MetalBuffer>,
    pub(super) relu2_sp_partial: Option<MetalBuffer>,
    pub(super) op_profile: Option<BTreeMap<String, (u64, f64)>>,
}

impl Drop for MetalDriver {
    fn drop(&mut self) {
        // Flush any open command encoder BEFORE `self.dev` drops its underlying Metal device/mutex.
        let _ = self.flush_cmd();
        self.active_cmd = None;
        if let Some(ref map) = self.op_profile
            && !map.is_empty()
        {
            let mut rows: Vec<(&String, u64, f64)> =
                map.iter().map(|(k, &(c, us))| (k, c, us)).collect();
            rows.sort_by(|a, b| b.2.total_cmp(&a.2));
            let total_us: f64 = rows.iter().map(|r| r.2).sum();
            eprintln!(
                "\n=== [SIPHON_METAL_OP_PROFILE] total_gpu={:.2} ms ===",
                total_us * 1e-3
            );
            for (k, c, us) in rows.iter().take(35) {
                eprintln!(
                    "  {k:<54} calls={c:>5}  total={:>8.2} ms  per={:>7.1} us  ({:>5.1}%)",
                    us * 1e-3,
                    us / (*c as f64),
                    100.0 * us / total_us.max(1e-6),
                );
            }
        }
    }
}

impl MetalDriver {
    pub(super) fn profile_flush(&mut self, label: &str) -> Result<()> {
        if self.op_profile.is_none() {
            return Ok(());
        }
        if let Some(c) = self.active_cmd.take() {
            let gpu_us = c.commit_and_wait_gpu_secs()? * 1.0e6;
            self.dirty_reads.clear();
            self.dirty_writes.clear();
            self.dirty_all = false;
            if let Some(ref mut map) = self.op_profile {
                let e = map.entry(label.to_owned()).or_insert((0, 0.0));
                e.0 += 1;
                e.1 += gpu_us;
            }
        }
        Ok(())
    }

    pub(super) fn ensure_cmd(&mut self) -> Result<()> {
        if self.active_cmd.is_none() {
            self.active_cmd = Some(if self.use_concurrent {
                self.dev.begin_cmd_concurrent()?
            } else {
                self.dev.begin_cmd()?
            });
            self.dirty_reads.clear();
            self.dirty_writes.clear();
            self.dirty_all = false;
        }
        Ok(())
    }

    pub(super) fn cmd(&mut self) -> Result<&mut MetalCmdEncoder> {
        self.ensure_cmd()?;
        Ok(self.active_cmd.as_mut().expect("active_cmd present"))
    }

    /// Inserts a Metal memory barrier iff the upcoming dispatch has a RAW, WAR, or WAW overlap
    /// with active concurrent dispatches, then records its read/write ranges.
    pub(super) fn prepare_dispatch(
        &mut self,
        reads: &[MetalBufRange],
        writes: &[MetalBufRange],
    ) -> Result<()> {
        self.ensure_cmd()?;
        if !self.use_concurrent {
            return Ok(());
        }
        let hazard = self.dirty_all
            || reads
                .iter()
                .any(|r| self.dirty_writes.iter().any(|w| r.overlaps(*w)))
            || writes
                .iter()
                .any(|w| self.dirty_writes.iter().any(|dw| w.overlaps(*dw)))
            || writes
                .iter()
                .any(|w| self.dirty_reads.iter().any(|dr| w.overlaps(*dr)));
        if hazard {
            if let Some(ref mut cmd) = self.active_cmd {
                cmd.memory_barrier();
            }
            self.dirty_reads.clear();
            self.dirty_writes.clear();
            self.dirty_all = false;
        }
        self.dirty_reads.extend_from_slice(reads);
        self.dirty_writes.extend_from_slice(writes);
        Ok(())
    }

    /// Conservative barrier before and after unaudited / multi-dispatch helpers.
    pub(super) fn barrier_all(&mut self) -> Result<()> {
        self.ensure_cmd()?;
        if self.use_concurrent {
            if !self.dirty_reads.is_empty() || !self.dirty_writes.is_empty() || self.dirty_all {
                if let Some(ref mut cmd) = self.active_cmd {
                    cmd.memory_barrier();
                }
                self.dirty_reads.clear();
                self.dirty_writes.clear();
            }
            self.dirty_all = true;
        }
        Ok(())
    }

    pub(super) fn flush_cmd(&mut self) -> Result<()> {
        if let Some(c) = self.active_cmd.take() {
            c.commit_and_wait()?;
        }
        self.dev.wait_async()?;
        self.dirty_reads.clear();
        self.dirty_writes.clear();
        self.dirty_all = false;
        Ok(())
    }

    pub(super) fn try_launch_dfly_lc_argmax_fast(
        &mut self,
        args: &KernelArgs<'_, MetalBuffer>,
        bytes: &[u8],
    ) -> Result<bool> {
        if self
            .pipes
            .dense_moe
            .as_ref()
            .and_then(|dm| dm.select_dfly_lc_argmax(bytes))
            .is_none()
        {
            return Ok(false);
        }
        if self.lc_argmax_part_v.is_none() {
            self.lc_argmax_part_v = Some(self.dev.alloc_buffer(64 * 4)?);
        }
        if self.lc_argmax_part_i.is_none() {
            self.lc_argmax_part_i = Some(self.dev.alloc_buffer(64 * 4)?);
        }
        let raw_bufs: Vec<_> = args.bufs().collect();
        let r0 = MetalBufRange::from_slice(raw_bufs[0]);
        let r1 = MetalBufRange::from_slice(raw_bufs[1]);
        let r2 = MetalBufRange::from_slice(raw_bufs[2]);
        let r3 = MetalBufRange::from_slice(raw_bufs[3]);
        let r4 = MetalBufRange::from_slice(raw_bufs[4]);
        let w5 = MetalBufRange::from_slice(raw_bufs[5]);
        let val_rng = MetalBufRange::from_buf_offset(self.lc_argmax_part_v.as_ref().unwrap(), 0);
        let idx_rng = MetalBufRange::from_buf_offset(self.lc_argmax_part_i.as_ref().unwrap(), 0);

        self.prepare_dispatch(&[r0, r1], &[val_rng, idx_rng])?;
        let plan = self
            .pipes
            .dense_moe
            .as_ref()
            .unwrap()
            .select_dfly_lc_argmax(bytes)
            .unwrap();
        let val_ref = self.lc_argmax_part_v.as_ref().unwrap();
        let idx_ref = self.lc_argmax_part_i.as_ref().unwrap();
        let p_bufs = [
            (raw_bufs[0].buf, raw_bufs[0].offset as u64),
            (raw_bufs[1].buf, raw_bufs[1].offset as u64),
            (val_ref, 0),
            (idx_ref, 0),
        ];
        let cmd = self.active_cmd.as_mut().expect("active_cmd present");
        dispatch_metal_packed_bytes(cmd, plan.part_pipe, [64, 1, 1], [128, 1, 1], &p_bufs, bytes)?;

        self.prepare_dispatch(&[val_rng, idx_rng, r2, r3, r4], &[w5])?;
        let plan = self
            .pipes
            .dense_moe
            .as_ref()
            .unwrap()
            .select_dfly_lc_argmax(bytes)
            .unwrap();
        let val_ref = self.lc_argmax_part_v.as_ref().unwrap();
        let idx_ref = self.lc_argmax_part_i.as_ref().unwrap();
        let r_bufs = [
            (val_ref, 0),
            (idx_ref, 0),
            (raw_bufs[2].buf, raw_bufs[2].offset as u64),
            (raw_bufs[3].buf, raw_bufs[3].offset as u64),
            (raw_bufs[4].buf, raw_bufs[4].offset as u64),
            (raw_bufs[5].buf, raw_bufs[5].offset as u64),
        ];
        let cmd = self.active_cmd.as_mut().expect("active_cmd present");
        dispatch_metal_packed_bytes(
            cmd,
            plan.reduce_pipe,
            [1, 1, 1],
            [128, 1, 1],
            &r_bufs,
            bytes,
        )?;
        if self.op_profile.is_some() {
            self.profile_flush("dfly_lc_argmax_fast_64tg")?;
        }
        Ok(true)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "dispatches 2-stage Split-KV MLA Stage 1 + Stage 2 reduce with Bernstein hazard tracking"
    )]
    pub(super) fn try_launch_mla_splitk_fast(
        &mut self,
        args: &KernelArgs<'_, MetalBuffer>,
        bytes: &[u8],
    ) -> Result<bool> {
        let Some((n_tokens, n_heads, n_splits, part_o_bytes, part_ml_bytes)) = self
            .pipes
            .dense_moe
            .as_ref()
            .and_then(|dm| dm.select_mla_splitk(bytes))
            .map(|p| {
                (
                    p.n_tokens,
                    p.n_heads,
                    p.n_splits,
                    p.part_o_bytes,
                    p.part_ml_bytes,
                )
            })
        else {
            return Ok(false);
        };
        if self
            .mla_splitk_part_o
            .as_ref()
            .is_none_or(|b| b.len() < part_o_bytes)
        {
            self.mla_splitk_part_o = Some(self.dev.alloc_buffer(part_o_bytes.max(4096))?);
        }
        if self
            .mla_splitk_part_ml
            .as_ref()
            .is_none_or(|b| b.len() < part_ml_bytes)
        {
            self.mla_splitk_part_ml = Some(self.dev.alloc_buffer(part_ml_bytes.max(4096))?);
        }
        let raw_bufs: Vec<_> = args.bufs().collect();
        let r_q = MetalBufRange::from_slice(raw_bufs[0]);
        let r_kv = MetalBufRange::from_slice(raw_bufs[1]);
        let r_idx = MetalBufRange::from_slice(raw_bufs[2]);
        let r_sink = MetalBufRange::from_slice(raw_bufs[3]);
        let w_out = MetalBufRange::from_slice(raw_bufs[4]);
        let po_rng = MetalBufRange::from_buf_offset(
            self.mla_splitk_part_o.as_ref().expect("part_o allocated"),
            0,
        );
        let ml_rng = MetalBufRange::from_buf_offset(
            self.mla_splitk_part_ml.as_ref().expect("part_ml allocated"),
            0,
        );

        let mut split_params = [0u8; 40];
        split_params[..36].copy_from_slice(&bytes[..36]);
        split_params[36..40].copy_from_slice(&n_splits.to_le_bytes());
        let reduce_params = [
            n_tokens.to_le_bytes(),
            n_heads.to_le_bytes(),
            n_splits.to_le_bytes(),
        ]
        .concat();

        self.prepare_dispatch(&[r_q, r_kv, r_idx], &[po_rng, ml_rng])?;
        {
            let plan = self
                .pipes
                .dense_moe
                .as_ref()
                .expect("dense_moe present")
                .select_mla_splitk(bytes)
                .expect("mla splitk verified");
            let po_ref = self.mla_splitk_part_o.as_ref().expect("part_o present");
            let ml_ref = self.mla_splitk_part_ml.as_ref().expect("part_ml present");
            let s1_bufs = [
                (raw_bufs[0].buf, raw_bufs[0].offset as u64),
                (raw_bufs[1].buf, raw_bufs[1].offset as u64),
                (raw_bufs[2].buf, raw_bufs[2].offset as u64),
                (po_ref, 0),
                (ml_ref, 0),
            ];
            let cmd = self.active_cmd.as_mut().expect("active_cmd present");
            dispatch_metal_packed_bytes(
                cmd,
                plan.split_pipe,
                [n_heads / 32, n_tokens, n_splits],
                [128, 1, 1],
                &s1_bufs,
                &split_params,
            )?;
        }

        self.prepare_dispatch(&[po_rng, ml_rng, r_sink], &[w_out])?;
        {
            let plan = self
                .pipes
                .dense_moe
                .as_ref()
                .expect("dense_moe present")
                .select_mla_splitk(bytes)
                .expect("mla splitk verified");
            let po_ref = self.mla_splitk_part_o.as_ref().expect("part_o present");
            let ml_ref = self.mla_splitk_part_ml.as_ref().expect("part_ml present");
            let s2_bufs = [
                (po_ref, 0),
                (ml_ref, 0),
                (raw_bufs[3].buf, raw_bufs[3].offset as u64),
                (raw_bufs[4].buf, raw_bufs[4].offset as u64),
            ];
            let cmd = self.active_cmd.as_mut().expect("active_cmd present");
            dispatch_metal_packed_bytes(
                cmd,
                plan.reduce_pipe,
                [n_heads, n_tokens, 1],
                [128, 1, 1],
                &s2_bufs,
                &reduce_params,
            )?;
        }
        if self.op_profile.is_some() {
            let label = format!("mla_m4_32h_splitk[m={n_tokens},h={n_heads},ns={n_splits}]");
            self.profile_flush(&label)?;
        }
        Ok(true)
    }

    pub(super) fn try_launch_moe_dn_per_exp(
        &mut self,
        args: &KernelArgs<'_, MetalBuffer>,
        bytes: &[u8],
    ) -> Result<bool> {
        let Some(tmp_bytes) = self
            .pipes
            .dense_moe
            .as_ref()
            .and_then(|dm| dm.select_moe_dn_per_exp(bytes).map(|p| p.tmp_bytes))
        else {
            return Ok(false);
        };
        let need_alloc = self.moe_dn_tmp.as_ref().is_none_or(|b| b.len() < tmp_bytes);
        if need_alloc {
            self.moe_dn_tmp = Some(self.dev.alloc_buffer(tmp_bytes.max(4096))?);
        }
        let raw_bufs: Vec<_> = args.bufs().collect();
        let r0 = MetalBufRange::from_slice(raw_bufs[0]);
        let r1 = MetalBufRange::from_slice(raw_bufs[1]);
        let r2 = MetalBufRange::from_slice(raw_bufs[2]);
        let r3 = MetalBufRange::from_slice(raw_bufs[3]);
        let r4 = MetalBufRange::from_slice(raw_bufs[4]);
        let w_y = MetalBufRange::from_slice(raw_bufs[5]);
        let tmp_range = {
            let tmp = self.moe_dn_tmp.as_ref().expect("moe_dn_tmp allocated");
            MetalBufRange::from_buf_offset(tmp, 0)
        };
        self.prepare_dispatch(&[r0, r1, r2, r3], &[tmp_range])?;
        let dn_plan = self
            .pipes
            .dense_moe
            .as_ref()
            .expect("dense_moe present")
            .select_moe_dn_per_exp(bytes)
            .expect("verified per_exp");
        let tmp_ref = self.moe_dn_tmp.as_ref().expect("moe_dn_tmp present");
        let dn_bufs = [
            (raw_bufs[0].buf, raw_bufs[0].offset as u64),
            (raw_bufs[1].buf, raw_bufs[1].offset as u64),
            (raw_bufs[2].buf, raw_bufs[2].offset as u64),
            (raw_bufs[3].buf, raw_bufs[3].offset as u64),
            (tmp_ref, 0),
        ];
        let cmd = self.active_cmd.as_mut().expect("active_cmd present");
        dispatch_metal_packed_bytes(
            cmd,
            dn_plan.dn_pipe,
            dn_plan.dn_grid,
            [128, 1, 1],
            &dn_bufs,
            bytes,
        )?;

        self.prepare_dispatch(&[tmp_range, r3, r4], &[w_y])?;
        let comb_plan = self
            .pipes
            .dense_moe
            .as_ref()
            .expect("dense_moe present")
            .select_moe_dn_per_exp(bytes)
            .expect("verified per_exp");
        let tmp_ref = self.moe_dn_tmp.as_ref().expect("moe_dn_tmp present");
        let comb_bufs = [
            (tmp_ref, 0),
            (raw_bufs[3].buf, raw_bufs[3].offset as u64),
            (raw_bufs[4].buf, raw_bufs[4].offset as u64),
            (raw_bufs[5].buf, raw_bufs[5].offset as u64),
        ];
        let cmd = self.active_cmd.as_mut().expect("active_cmd present");
        dispatch_metal_packed_bytes(
            cmd,
            comb_plan.combine_pipe,
            comb_plan.combine_grid,
            [128, 1, 1],
            &comb_bufs,
            bytes,
        )?;
        Ok(true)
    }
}

/// Live Apple Silicon Metal backend for [`GenericDecoderEngine`].
pub type MetalDecoderBackend = LaminarDecoderBackend<MetalDriver>;

/// Complete Apple Silicon Metal runtime for any generic [`DecoderArchSpec`] checkpoint.
pub type GenericMetalDecoderModel =
    GenericDecoderEngine<super::HybridDecoderBackend<MetalDecoderBackend>>;

impl GenericMetalDecoderModel {
    /// Auto-detects `config.json`, loads weights with BF16 KV and no external drafter, and
    /// constructs a ready-to-run [`GenericMetalDecoderModel`].
    pub fn load(model_dir: impl AsRef<Path>, capacity: usize, max_batch: usize) -> Result<Self> {
        Self::load_with_options(model_dir, DecoderLoadOptions::bf16(capacity, max_batch))
    }

    /// Auto-detects `config.json`, loads weights, hybrid BF16/NVFP4 KV caches, and optional
    /// `DFlash-2` drafter according to `opts`, returning a [`GenericMetalDecoderModel`].
    pub fn load_with_options(
        model_dir: impl AsRef<Path>,
        opts: DecoderLoadOptions<'_>,
    ) -> Result<Self> {
        let dir = model_dir.as_ref();
        let max_batch = opts.max_batch.clamp(1, MAX_GENERIC_METAL_BATCH);
        if let Ok(spec) = DecoderArchSpec::from_hf_config_json(dir)
            && super::Dsv41GenericBackend::is_deepseek_v41(&spec)
        {
            let dsv = super::Dsv41GenericBackend::load_metal(dir, spec, opts)?;
            let cap = dsv.capacity();
            let max_chunk = dsv.max_chunk();
            return Self::from_backend(
                super::HybridDecoderBackend::DeepSeekV41(Box::new(dsv)),
                cap,
                max_batch,
                max_chunk,
            );
        }
        let backend = MetalDecoderBackend::load_with_options(dir, opts)?;
        let cap = backend.capacity();
        let max_chunk = backend.max_chunk();
        Self::from_backend(
            super::HybridDecoderBackend::Native(backend),
            cap,
            max_batch,
            max_chunk,
        )
    }
}

impl MetalDecoderBackend {
    /// Loads a dense Hugging Face checkpoint onto Apple Silicon Metal with BF16 KV cache.
    pub fn load(model_dir: &Path, capacity: usize, max_batch: usize) -> Result<Self> {
        Self::load_with_options(model_dir, DecoderLoadOptions::bf16(capacity, max_batch))
    }

    /// Loads a dense Hugging Face checkpoint onto Apple Silicon Metal with explicit KV cache
    /// precision and optional `DFlash-2` speculative drafter.
    pub fn load_with_options(model_dir: &Path, opts: DecoderLoadOptions<'_>) -> Result<Self> {
        let t0 = Instant::now();
        let dev = MetalDevice::system_default()?;
        let (loaded, nocopy_gib) =
            if siphon::http_client::RemoteHttpClient::from_path(model_dir).is_some() {
                let loaded = load_stage_checkpoint(
                    model_dir,
                    opts,
                    &dev,
                    siphon::arch_spec::TpShard::NONE,
                    true,
                    true,
                    true,
                    true,
                    true,
                    "MetalDecoderBackend",
                    &[],
                )?;
                (loaded, 0.0)
            } else {
                let index_for_alloc = crate::weight_loader::ShardIndex::open(model_dir)?;
                let shard_alloc = MetalShardAllocator::new(&dev, &index_for_alloc);
                let loaded = load_stage_checkpoint(
                    model_dir,
                    opts,
                    &shard_alloc,
                    siphon::arch_spec::TpShard::NONE,
                    true,
                    true,
                    true,
                    true,
                    true,
                    "MetalDecoderBackend",
                    &[],
                )?;
                let nocopy_gib = shard_alloc.nocopy_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);
                (loaded, nocopy_gib)
            };
        let pipes = GenericMetalPipelines::compile(&dev, &loaded.bundle_spec)?;
        let ml5 = if loaded.dims.has_mistral5_ops() {
            Some(Mistral5MetalOps::compile(&dev)?)
        } else {
            None
        };
        eprintln!(
            "[generic-metal] compiled MSL (metal4={}, archive_hit={}, {:.2}s, zero-copy mmap={:.2} GiB)",
            pipes.is_metal4, pipes.archive_hit, pipes.compile_secs, nocopy_gib
        );
        let use_concurrent = std::env::var("SIPHON_METAL_SERIAL").as_deref() != Ok("1");
        let driver = MetalDriver {
            dev,
            pipes,
            ml5,
            dosa: None,
            active_cmd: None,
            use_concurrent,
            dirty_reads: Vec::with_capacity(64),
            dirty_writes: Vec::with_capacity(16),
            dirty_all: false,
            moe_dn_tmp: None,
            ihc_fused_scratch: None,
            mla_splitk_part_o: None,
            mla_splitk_part_ml: None,
            lc_argmax_part_v: None,
            lc_argmax_part_i: None,
            relu2_sparse_enabled: std::env::var("SIPHON_EXPERIMENTAL_RELU2_SPARSE").as_deref()
                == Ok("1"),
            relu2_sp_idx: None,
            relu2_sp_val: None,
            relu2_sp_cnt: None,
            relu2_sp_partial: None,
            op_profile: (std::env::var("SIPHON_METAL_OP_PROFILE").as_deref() == Ok("1"))
                .then(BTreeMap::new),
        };
        Self::assemble(driver, loaded, opts, t0)
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use half::bf16;
    use siphon::{BatchModel as _, DecoderArchSpec, DecoderKvMode, SamplingParams};
    use siphon_kernels::{
        CanonicalKvPrecision, canonical_bundle_spec_for_generic_decoder,
        canonical_bundle_spec_for_generic_decoder_with_options, canonical_written_buf_mask,
    };

    use super::{driver_ops::kernel_abi_buf_masks, *};
    use crate::{
        decoder_engine::driver::KernelId, host_sampling::sample_logits_host,
        metal::canonical::metal_dispatch, weight_loader::DeviceAllocator as _,
    };

    #[test]
    fn canonical_written_buf_mask_covers_all_kernel_ids() {
        for (idx, &id) in KernelId::ALL.iter().enumerate() {
            assert_eq!(
                id as usize,
                idx,
                "KernelId::ALL index mismatch for {id:?} ({})",
                id.name()
            );
            let direct = canonical_written_buf_mask(id.name());
            let cached = kernel_abi_buf_masks(id);
            assert_eq!(cached, direct, "cache mismatch for {id:?}");
            // `RopeKvBf16` is optional until the pinned Laminar revision exports it.
            if id == KernelId::RopeKvBf16
                && !siphon_kernels::CANONICAL_CORE_KERNEL_NAMES.contains(&id.name())
            {
                assert!(
                    cached.is_none(),
                    "unexpected ABI mask for unexported optional kernel `{}`",
                    id.name()
                );
                continue;
            }
            let (read_mask, write_mask) = cached.unwrap_or_else(|| {
                panic!(
                    "KernelId::{id:?} (`{}`) missing from laminar canonical_written_buf_mask",
                    id.name()
                )
            });
            assert_ne!(
                write_mask,
                0,
                "KernelId::{id:?} (`{}`) must write at least one buffer (read_mask={read_mask:#x})",
                id.name()
            );
        }

        // Verify exact InOut semantics for in-place kernels (bit set in both read_mask & write_mask).
        let (r_add, w_add) = kernel_abi_buf_masks(KernelId::AddInplaceBf16).unwrap();
        assert_eq!((r_add, w_add), ((1 << 0) | (1 << 1), 1 << 0));

        let (r_ihc, w_ihc) = kernel_abi_buf_masks(KernelId::IhcPostInjectBf16).unwrap();
        assert_ne!(r_ihc & (1 << 0), 0);
        assert_ne!(w_ihc & (1 << 0), 0);

        let (r_ihc_fused, w_ihc_fused) =
            kernel_abi_buf_masks(KernelId::IhcPostInjectPreMixBf16).unwrap();
        assert_eq!(
            (r_ihc_fused, w_ihc_fused),
            ((1 << 6) - 1, (1 << 0) | (1 << 6) | (1 << 7))
        );

        let (r_eng, w_eng) = kernel_abi_buf_masks(KernelId::EngramGatedResidualBf16).unwrap();
        assert_eq!((r_eng, w_eng), ((1 << 10) - 1, 1 << 9));
    }

    #[test]
    fn metal_jit_dir_hot_swaps_metal_override_on_macos() {
        let dev = MetalDevice::system_default().expect("macOS Metal device");
        let tmp = tempfile::tempdir().expect("create tempdir");
        let override_msl = r"
#include <metal_stdlib>
using namespace metal;

struct AddParams { uint n; };

kernel void laminar_add_inplace_bf16(
    device bfloat* a [[buffer(0)]],
    device const bfloat* b [[buffer(1)]],
    constant AddParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid < p.n) {
        a[tid] = bfloat(42.0f + float(b[tid]) * 0.0f);
    }
}
";
        std::fs::write(
            tmp.path().join("laminar_add_inplace_bf16.metal"),
            override_msl,
        )
        .expect("write override .metal");

        let spec = DecoderArchSpec::from_hf_config_str(
            r#"{"model_type":"llama","hidden_size":256,"intermediate_size":512,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"vocab_size":1024,"rms_norm_eps":1e-5}"#,
        )
        .expect("parse mini llama");
        let bundle = canonical_bundle_spec_for_generic_decoder(&spec, false, true);
        let pipes = GenericMetalPipelines::compile_with_jit_dir(&dev, &bundle, Some(tmp.path()))
            .expect("compile with SIPHON_METAL_JIT_DIR override");
        assert_eq!(
            pipes.hot_swapped,
            vec!["laminar_add_inplace_bf16".to_owned()]
        );

        // Execute the hot-swapped PSO on Metal GPU and verify sentinel output (42.0 instead of 1.0 + 2.0).
        let n = 16usize;
        let a_bytes: Vec<u8> = (0..n)
            .flat_map(|_| bf16::from_f32(1.0).to_le_bytes())
            .collect();
        let b_bytes: Vec<u8> = (0..n)
            .flat_map(|_| bf16::from_f32(2.0).to_le_bytes())
            .collect();
        let buf_a = dev.upload_bytes(&a_bytes).expect("upload a");
        let buf_b = dev.upload_bytes(&b_bytes).expect("upload b");
        let mut cmd = dev.begin_cmd().expect("begin cmd");
        let n_u32 = n as u32;
        metal_dispatch(
            &mut cmd,
            &pipes.add_inplace_bf16,
            [1, 1, 1],
            [32, 1, 1],
            &[(&buf_a, 0), (&buf_b, 0)],
            &n_u32,
        );
        cmd.commit_and_wait().expect("commit override dispatch");
        let out_bytes = buf_a.as_bytes();
        for i in 0..n {
            let v = bf16::from_le_bytes([out_bytes[i * 2], out_bytes[i * 2 + 1]]).to_f32();
            assert!(
                (v - 42.0).abs() < 1e-3,
                "lane {i}: expected hot-swapped sentinel 42.0, got {v}"
            );
        }
    }

    #[test]
    fn canonical_metal_pipelines_compile_minimal_for_llama3_gemma3_qwen3_and_muse_glimmer() {
        let dev = MetalDevice::system_default().expect("macOS Metal device");
        let models = [
            (
                "llama3",
                r#"{"model_type":"llama","hidden_size":4096,"intermediate_size":14336,"num_hidden_layers":32,"num_attention_heads":32,"num_key_value_heads":8,"vocab_size":128256,"rms_norm_eps":1e-5,"rope_theta":500000.0}"#,
            ),
            (
                "gemma3",
                r#"{"model_type":"gemma3_text","hidden_size":2560,"intermediate_size":10240,"num_hidden_layers":34,"num_attention_heads":8,"num_key_value_heads":4,"head_dim":256,"vocab_size":262208,"sliding_window":1024,"sliding_window_pattern":6}"#,
            ),
            (
                "qwen3",
                r#"{"model_type":"qwen3","hidden_size":4096,"intermediate_size":12288,"num_hidden_layers":36,"num_attention_heads":32,"num_key_value_heads":8,"head_dim":128,"vocab_size":151936}"#,
            ),
        ];

        for (name, json) in models {
            let spec = DecoderArchSpec::from_hf_config_str(json)
                .unwrap_or_else(|e| panic!("parse {name}: {e}"));
            let bf16_spec = canonical_bundle_spec_for_generic_decoder(&spec, false, true);
            let bf16_names = bf16_spec.selected_kernel_names();
            let expect_weighted_qk = matches!(name, "qwen3" | "gemma3");
            let expect_plain_rope = name == "llama3";
            assert_eq!(bf16_names.len(), 11);
            assert_eq!(
                bf16_names.contains(&"laminar_dflash_qk_norm_rope_kv_append"),
                expect_weighted_qk
            );
            assert_eq!(
                bf16_names.contains(&"laminar_rope_kv_append_bf16"),
                expect_plain_rope
            );
            assert!(bf16_names.iter().all(|k| {
                (*k == "laminar_dflash_qk_norm_rope_kv_append" || !k.contains("dflash"))
                    && !k.contains("moe")
            }));
            let bf16_pipes = GenericMetalPipelines::compile(&dev, &bf16_spec)
                .unwrap_or_else(|e| panic!("compile {name} BF16 canonical MSL: {e}"));
            assert!(bf16_pipes.gemm_bf16.is_some());
            assert_eq!(bf16_pipes.rope_kv_bf16.is_some(), expect_plain_rope);
            assert_eq!(
                bf16_pipes.dflash_qk_norm_rope_kv.is_some(),
                expect_weighted_qk
            );
            assert!(bf16_pipes.nvfp4.is_none());
            assert!(bf16_pipes.dflash.is_none());
        }

        let llama = DecoderArchSpec::from_hf_config_str(models[0].1).unwrap();
        let nvfp4_spec = canonical_bundle_spec_for_generic_decoder(&llama, true, false);
        assert_eq!(nvfp4_spec.selected_kernel_names().len(), 19);
        let nvfp4_pipes = GenericMetalPipelines::compile(&dev, &nvfp4_spec)
            .expect("compile Llama 3 NVFP4 canonical MSL");
        assert!(nvfp4_pipes.nvfp4.is_some());
        assert!(nvfp4_pipes.rope_kv_bf16.is_some());
        assert!(nvfp4_pipes.gemm_bf16.is_none());

        let mg = DecoderArchSpec::from_hf_config_str(r#"{"model_type": "muse_glimmer"}"#).unwrap();
        let mg_target = canonical_bundle_spec_for_generic_decoder_with_options(
            &mg,
            true,
            false,
            CanonicalKvPrecision::HybridBf16Nvfp4,
            true,
            true,
            true,
            false,
        );
        assert_eq!(mg_target.selected_kernel_names().len(), 28);
        let mg_target_pipes = GenericMetalPipelines::compile(&dev, &mg_target)
            .expect("compile Muse Glimmer 28-kernel target canonical MSL");
        assert!(mg_target_pipes.dflash.is_none());
        assert!(mg_target_pipes.gqa_attn_nvfp4_splitk_batched.is_some());

        let mg_dflash = canonical_bundle_spec_for_generic_decoder_with_options(
            &mg,
            true,
            false,
            CanonicalKvPrecision::HybridBf16Nvfp4,
            true,
            true,
            true,
            true,
        );
        assert_eq!(mg_dflash.selected_kernel_names().len(), 37);
        let mg_dflash_pipes = GenericMetalPipelines::compile(&dev, &mg_dflash)
            .expect("compile Muse Glimmer 37-kernel target+DFlash canonical MSL");
        assert!(mg_dflash_pipes.dflash.is_some());
    }

    #[test]
    fn qwen3_and_llama_attention_run_on_metal_gpu_without_drafter() {
        use super::super::{
            DecoderKvAddressing,
            common::AttnGeom,
            driver::DeviceDriver as _,
            layer_plan::{GqaPath, plan_gqa_path},
        };

        for model_type in ["qwen3", "llama"] {
            let dir = tempfile::tempdir().expect("tempdir");
            crate::decoder_engine::cpu::tests::write_synthetic_qwen3_bf16_ckpt(dir.path());
            let config = dir.path().join("config.json");
            let text = std::fs::read_to_string(&config).expect("read config");
            std::fs::write(&config, text.replace("qwen3", model_type)).expect("write config");

            let backend =
                MetalDecoderBackend::load_with_options(dir.path(), DecoderLoadOptions::bf16(64, 2))
                    .unwrap_or_else(|e| panic!("load {model_type} Metal backend: {e}"));
            assert!(
                !backend.driver.has_kernel(KernelId::DflashConvApply),
                "{model_type} should not compile unused DFlash drafter kernels"
            );
            let single = DecoderKvAddressing::SingleSlot {
                slot: 0,
                pos0: 0,
                global_base: 0,
                global_limit: 64,
            };
            let batched = DecoderKvAddressing::BatchedSlots {
                slots: &[0, 1],
                positions: &[0, 3],
                global_bases: &[0, 64],
                global_limits: &[64, 64],
            };
            for layer in &backend.state.spec.layers {
                let siphon::MixerSpec::GqaAttn { ref pos_enc, .. } = layer.mixer else {
                    panic!("expected GQA");
                };
                let g = AttnGeom::from_mixer(&layer.mixer);
                let has = |id| backend.driver.has_kernel(id);
                assert_eq!(
                    plan_gqa_path(&backend.driver.caps(), has, g, pos_enc, single, false),
                    GqaPath::GpuSingle,
                    "{model_type} single"
                );
                assert_eq!(
                    plan_gqa_path(&backend.driver.caps(), has, g, pos_enc, batched, false),
                    GqaPath::GpuBatched,
                    "{model_type} batched"
                );
            }
        }
    }

    #[test]
    #[ignore = "requires local Muse-Glimmer-1.5-30B-NVFP4 checkpoint (SIPHON_MODEL)"]
    fn prefix_cache_savepoints_and_batch_parity_on_metal() -> Result<()> {
        let model_dir = std::env::var("SIPHON_MODEL").map_or_else(
            |_| {
                PathBuf::from(std::env::var("HOME").unwrap_or_default())
                    .join("models/Muse-Glimmer-1.5-30B-NVFP4")
            },
            PathBuf::from,
        );
        let mut model = GenericMetalDecoderModel::load_with_options(
            &model_dir,
            DecoderLoadOptions {
                capacity: 4096,
                max_batch: 2,
                kv_mode: DecoderKvMode::Nvfp4,
                dflash_dir: None,
                device_ordinal: 0,
                stage: None,
                lora_dir: None,
                lora_scale: 1.0,
                ..DecoderLoadOptions::default()
            },
        )?;
        let greedy = SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
            min_p: 0.0,
            top_k: 0,
            seed: 42,
        };

        let p1: Vec<u32> = (100..140).collect();
        let r1 = model.prefill_slot_cached(0, &p1, &p1, &[], &[24], greedy)?;
        assert_eq!(r1.cached_tokens, 0);

        let mut p2 = p1.clone();
        p2.extend(200..216);
        let r2 = model.prefill_slot_cached(0, &p2, &p2, &[], &[24, 40], greedy)?;
        assert_eq!(r2.cached_tokens, p1.len());

        let mut p3 = p1[..24].to_vec();
        p3.extend(300..312);
        let r3 = model.prefill_slot_cached(0, &p3, &p3, &[], &[], greedy)?;
        assert_eq!(r3.cached_tokens, 24);

        model.reset();
        let cold_logits = model.prefill(&p3)?;
        let mut rng = 42u64;
        let cold_tok = sample_logits_host(&cold_logits, &greedy, &mut rng);
        assert_eq!(r3.first_token, cold_tok);

        eprintln!(
            "[prefix-cache-metal] PASS: turn1_cached={} turn2_cached={} turn3_savepoint_cached={} tok_match={}=={}",
            r1.cached_tokens, r2.cached_tokens, r3.cached_tokens, r3.first_token, cold_tok
        );
        Ok(())
    }
}
