//! Shared `DFlash-2` speculative drafter geometry, per-slot KV ring management, common scratch
//! buffers, and host codebook / verification input helpers used across CUDA (`dflash_cuda.rs`),
//! ROCm (`dflash_rocm.rs`), and Metal (`dflash_metal.rs`).

use anyhow::Result;
use siphon::MuseGlimmerDflashConfig;

use super::dflash_slots::{DFLASH_BACKLOG_ROWS, DflashSlotCtx};
#[cfg(any(target_os = "linux", target_os = "windows", test))]
use crate::{
    dflash2_generic::{Dflash2DraftStep, walk_dflash2_selector_host},
    host_sampling::splitmix64_f32,
    nvfp4_host::parse_bf16_u16,
    weight_loader::ShardIndex,
};
use crate::{
    kv_pool::SwaPrefixSnapshot, linear_weights::DeviceBuffer, weight_loader::DeviceAllocator,
};

/// Emits the identical per-slot bookkeeping & snapshot-layout accessors shared by
/// `Dflash2CudaState` and `Dflash2RocmState`.
#[cfg(any(target_os = "linux", target_os = "windows"))]
macro_rules! impl_dflash_state_common {
    () => {
        #[inline]
        pub(super) const fn total_bytes(&self) -> usize {
            self.total_bytes
        }

        #[inline]
        pub(super) const fn spec(&self) -> Dflash2Spec {
            dflash2_spec_from_config(&self.cfg)
        }

        #[inline]
        pub(super) fn set_ctx_len(&mut self, slot: usize, ctx_len: usize) {
            self.slots[slot].ctx.set_len(ctx_len);
        }

        #[inline]
        pub(super) fn must_flush_before(&self, slot: usize, pos: usize) -> bool {
            self.slots[slot].ctx.must_flush_before(pos)
        }

        #[inline]
        pub(super) fn take_backlog(&mut self, slot: usize) -> Option<(usize, usize)> {
            self.slots[slot].ctx.take_backlog()
        }

        pub(super) fn snapshot_layer_bytes(&self) -> Vec<usize> {
            dflash_snapshot_layer_bytes(&self.slots)
        }
    };
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
pub(super) use impl_dflash_state_common;

/// Precomputed dimensions and byte footprints derived from [`MuseGlimmerDflashConfig`].
#[derive(Clone, Copy, Debug)]
pub(super) struct Dflash2Geom {
    pub h: usize,
    pub inter: usize,
    pub q_w: usize,
    pub kv_w: usize,
    pub conv_coeffs: usize,
    pub ring_bytes: usize,
    pub b: usize,
    pub n_slots: usize,
    pub tap_row_bytes: usize,
    pub backlog_bytes: usize,
}

impl Dflash2Geom {
    /// Extracts all derived `DFlash-2` dimensions and byte sizes from `cfg`.
    #[must_use]
    pub(super) fn from_config(cfg: &MuseGlimmerDflashConfig) -> Self {
        let h = cfg.hidden_size;
        let q_w = cfg.num_attention_heads * cfg.head_dim;
        let kv_w = cfg.num_key_value_heads * cfg.head_dim;
        let tap_row_bytes = 5 * h * 2;
        Self {
            h,
            inter: cfg.intermediate_size,
            q_w,
            kv_w,
            conv_coeffs: 2 * cfg.conv_kernel_size * (h / cfg.conv_group_size),
            ring_bytes: cfg.sliding_window * kv_w * 2,
            b: cfg.block_size,
            n_slots: cfg.num_draft_tokens(),
            tap_row_bytes,
            backlog_bytes: DFLASH_BACKLOG_ROWS * tap_row_bytes,
        }
    }
}

/// One request slot's `DFlash-2` context: per-layer SWA KV rings and batched-step tap backlog.
pub(super) struct Dflash2Slot<B> {
    pub(super) kv_k: Vec<B>,
    pub(super) kv_v: Vec<B>,
    /// `[DFLASH_BACKLOG_ROWS, 5, hidden]` BF16 taps in the same packed layout as `packed_taps`.
    pub(super) backlog: B,
    pub(super) ctx: DflashSlotCtx,
}

/// Allocates `max_batch` [`Dflash2Slot`] instances (per-layer KV rings + tap backlog) via `alloc`.
pub(super) fn allocate_dflash2_slots<A: DeviceAllocator>(
    alloc: &A,
    cfg: &MuseGlimmerDflashConfig,
    geom: Dflash2Geom,
    max_batch: usize,
) -> Result<Vec<Dflash2Slot<A::Buf>>> {
    let alloc_rings = || {
        (0..cfg.num_hidden_layers)
            .map(|_| alloc.alloc_zeros(geom.ring_bytes))
            .collect::<Result<Vec<_>>>()
    };
    (0..max_batch)
        .map(|_| {
            Ok(Dflash2Slot {
                kv_k: alloc_rings()?,
                kv_v: alloc_rings()?,
                backlog: alloc.alloc_zeros(geom.backlog_bytes)?,
                ctx: DflashSlotCtx::default(),
            })
        })
        .collect()
}

/// Returns per-drafter-layer KV ring byte sizes for host-RAM prefix snapshots.
#[must_use]
pub(super) fn dflash_snapshot_layer_bytes<B: DeviceBuffer>(slots: &[Dflash2Slot<B>]) -> Vec<usize> {
    slots[0].kv_k.iter().map(DeviceBuffer::byte_len).collect()
}

/// Sums total device bytes across all slots' KV rings and tap backlogs.
#[must_use]
#[cfg_attr(
    not(any(target_os = "linux", target_os = "windows", test)),
    expect(dead_code, reason = "used by CUDA VRAM budget telemetry")
)]
pub(super) fn dflash_slots_byte_len<B: DeviceBuffer>(slots: &[Dflash2Slot<B>]) -> usize {
    slots
        .iter()
        .map(|s| {
            s.kv_k.iter().map(DeviceBuffer::byte_len).sum::<usize>()
                + s.kv_v.iter().map(DeviceBuffer::byte_len).sum::<usize>()
                + s.backlog.byte_len()
        })
        .sum()
}

/// Copies `slot`'s `DFlash-2` KV rings into `snap`.
pub(super) fn copy_dflash_slot_snapshot_to_host<B, E, F>(
    slot: &Dflash2Slot<B>,
    snap: &mut SwaPrefixSnapshot,
    mut copy_from_dev: F,
) -> std::result::Result<(), E>
where
    F: FnMut(&B, &mut [u8]) -> std::result::Result<(), E>,
{
    for (i, (k, v)) in slot.kv_k.iter().zip(slot.kv_v.iter()).enumerate() {
        copy_from_dev(k, &mut snap.dflash_k[i])?;
        copy_from_dev(v, &mut snap.dflash_v[i])?;
    }
    Ok(())
}

/// Restores `slot`'s `DFlash-2` KV rings from `snap` and resets `slot.ctx` to `snap.tokens.len()`.
pub(super) fn restore_dflash_slot_snapshot_from_host<B, E, F>(
    slot: &mut Dflash2Slot<B>,
    snap: &SwaPrefixSnapshot,
    mut copy_to_dev: F,
) -> std::result::Result<(), E>
where
    F: FnMut(&[u8], &mut B) -> std::result::Result<(), E>,
{
    for (i, (k, v)) in slot.kv_k.iter_mut().zip(slot.kv_v.iter_mut()).enumerate() {
        copy_to_dev(&snap.dflash_k[i], k)?;
        copy_to_dev(&snap.dflash_v[i], v)?;
    }
    slot.ctx = DflashSlotCtx::default();
    slot.ctx.set_len(snap.tokens.len());
    Ok(())
}

/// The 16 shared device-resident BF16 activation scratch buffers required by every `DFlash-2`
/// backend (`CUDA`, `ROCm`, and `Metal`).
pub(super) struct Dflash2CommonBufs<B> {
    pub(super) packed_taps: B,
    pub(super) blk_h: B,
    pub(super) blk_norm: B,
    pub(super) blk_conv_delta: B,
    pub(super) blk_conv_in: B,
    pub(super) blk_conv_out: B,
    pub(super) blk_q: B,
    pub(super) blk_k: B,
    pub(super) blk_v: B,
    pub(super) blk_attn_out: B,
    pub(super) blk_o_out: B,
    pub(super) blk_gate: B,
    pub(super) blk_up: B,
    pub(super) blk_swiglu: B,
    pub(super) blk_down: B,
    pub(super) h_proj: B,
}

impl<B: DeviceBuffer> Dflash2CommonBufs<B> {
    /// Allocates all 16 shared `DFlash-2` scratch buffers via `alloc`.
    pub(super) fn alloc<A: DeviceAllocator<Buf = B>>(
        alloc: &A,
        cfg: &MuseGlimmerDflashConfig,
        geom: Dflash2Geom,
        max_chunk: usize,
        always_alloc_mlp_sep: bool,
        min_buf_bytes: usize,
    ) -> Result<Self> {
        let sz = |bytes: usize| bytes.max(min_buf_bytes);
        let mlp_sep_bytes = if !always_alloc_mlp_sep && cfg.is_nvfp4 {
            min_buf_bytes
        } else {
            sz(geom.b * geom.inter * 2)
        };
        Ok(Self {
            packed_taps: alloc.alloc_zeros(sz(max_chunk * geom.tap_row_bytes))?,
            blk_h: alloc.alloc_zeros(sz(geom.b * geom.h * 2))?,
            blk_norm: alloc.alloc_zeros(sz(geom.b * geom.h * 2))?,
            blk_conv_delta: alloc.alloc_zeros(sz(geom.b * geom.conv_coeffs * 2))?,
            blk_conv_in: alloc.alloc_zeros(sz(geom.b * geom.h * 2))?,
            blk_conv_out: alloc.alloc_zeros(sz(geom.b * geom.h * 2))?,
            blk_q: alloc.alloc_zeros(sz(geom.b * geom.q_w * 2))?,
            blk_k: alloc.alloc_zeros(sz(geom.b * geom.kv_w * 2))?,
            blk_v: alloc.alloc_zeros(sz(geom.b * geom.kv_w * 2))?,
            blk_attn_out: alloc.alloc_zeros(sz(geom.b * geom.q_w * 2))?,
            blk_o_out: alloc.alloc_zeros(sz(geom.b * geom.h * 2))?,
            blk_gate: alloc.alloc_zeros(mlp_sep_bytes)?,
            blk_up: alloc.alloc_zeros(mlp_sep_bytes)?,
            blk_swiglu: alloc.alloc_zeros(sz(geom.b * geom.inter * 2))?,
            blk_down: alloc.alloc_zeros(sz(geom.b * geom.h * 2))?,
            h_proj: alloc.alloc_zeros(sz(geom.n_slots * 256 * 2))?,
        })
    }

    #[must_use]
    #[cfg_attr(
        not(any(target_os = "linux", target_os = "windows", test)),
        expect(dead_code, reason = "used by CUDA VRAM budget telemetry")
    )]
    pub(super) fn byte_len(&self) -> usize {
        self.packed_taps.byte_len()
            + self.blk_h.byte_len()
            + self.blk_norm.byte_len()
            + self.blk_conv_delta.byte_len()
            + self.blk_conv_in.byte_len()
            + self.blk_conv_out.byte_len()
            + self.blk_q.byte_len()
            + self.blk_k.byte_len()
            + self.blk_v.byte_len()
            + self.blk_attn_out.byte_len()
            + self.blk_o_out.byte_len()
            + self.blk_gate.byte_len()
            + self.blk_up.byte_len()
            + self.blk_swiglu.byte_len()
            + self.blk_down.byte_len()
            + self.h_proj.byte_len()
    }
}

/// Host-resident candidate selector predecessor/successor codebooks (`0 B` VRAM, CUDA & ROCm).
#[cfg(any(target_os = "linux", target_os = "windows", test))]
pub(super) struct Dflash2HostCodebooks {
    pub(super) pred: Vec<u16>,
    pub(super) succ: Vec<u16>,
}

#[cfg(any(target_os = "linux", target_os = "windows", test))]
impl Dflash2HostCodebooks {
    #[cfg_attr(
        not(any(target_os = "linux", target_os = "windows")),
        expect(dead_code, reason = "used by CUDA and ROCm DFlash-2 loaders")
    )]
    pub(super) fn load(index: &ShardIndex, cfg: &MuseGlimmerDflashConfig) -> Result<Self> {
        let shape = [cfg.vocab_size, cfg.selector_rank];
        Ok(Self {
            pred: parse_bf16_u16(
                index.checkpoint(),
                "candidate_selector.predecessor_codebook",
                &shape,
            )?,
            succ: parse_bf16_u16(
                index.checkpoint(),
                "candidate_selector.successor_codebook",
                &shape,
            )?,
        })
    }

    #[inline]
    #[must_use]
    pub(super) fn host_bytes(&self) -> usize {
        (self.pred.len() + self.succ.len()) * 2
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "forwards selector readback buffers"
    )]
    pub(super) fn walk_from_h_proj_bytes(
        &self,
        cfg: &MuseGlimmerDflashConfig,
        anchor_tok: u32,
        ids: &[u32],
        vals: &[f32],
        h_proj_bytes: &[u8],
        temperature: f32,
        rng: &mut u64,
    ) -> Dflash2DraftStep {
        let h_proj_u16 = super::common::le_bytes_to_u16_vec(h_proj_bytes);
        walk_dflash2_selector_host(
            anchor_tok,
            ids,
            vals,
            &h_proj_u16,
            &self.pred,
            &self.succ,
            cfg.num_draft_tokens(),
            cfg.selector_top_k,
            cfg.selector_rank,
            temperature,
            rng,
        )
    }
}

/// Flattened host proposal distributions and `splitmix64` uniforms for GPU rejection sampling.
#[cfg(any(target_os = "linux", target_os = "windows", test))]
pub(super) struct Dflash2VerifyHostInputs {
    pub(super) flat_q: Vec<f32>,
    pub(super) rng_u: Vec<f32>,
}

#[cfg(any(target_os = "linux", target_os = "windows", test))]
impl Dflash2VerifyHostInputs {
    #[must_use]
    pub(super) fn prepare(
        cfg: &MuseGlimmerDflashConfig,
        draft: &Dflash2DraftStep,
        rng: &mut u64,
    ) -> Self {
        let top_k = cfg.selector_top_k;
        let mut flat_q = Vec::with_capacity(cfg.num_draft_tokens() * top_k);
        for row in &draft.proposal_q_rows {
            flat_q.extend_from_slice(&row[..top_k]);
        }
        let rng_u = (0..cfg.block_size * 2)
            .map(|_| splitmix64_f32(rng))
            .collect();
        Self { flat_q, rng_u }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weight_loader::HostAllocator;

    #[test]
    fn dflash_common_slots_bufs_and_verify_inputs() -> Result<()> {
        let cfg = MuseGlimmerDflashConfig {
            hidden_size: 64,
            intermediate_size: 128,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 16,
            vocab_size: 32,
            block_size: 4,
            mask_token_id: 0,
            sliding_window: 16,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000.0,
            conv_kernel_size: 3,
            conv_group_size: 16,
            selector_top_k: 4,
            selector_rank: 8,
            target_layer_ids: vec![0, 1, 2, 3, 4],
            output_multiplier: 1.0,
            final_logit_softcapping: 0.0,
            is_nvfp4: true,
        };
        let geom = Dflash2Geom::from_config(&cfg);
        assert_eq!((geom.n_slots, geom.conv_coeffs), (3, 24));
        let mut slots = allocate_dflash2_slots(&HostAllocator, &cfg, geom, 2)?;
        assert_eq!(
            dflash_snapshot_layer_bytes(&slots),
            vec![geom.ring_bytes; 2]
        );
        assert_eq!(
            dflash_slots_byte_len(&slots),
            2 * (4 * geom.ring_bytes + geom.backlog_bytes)
        );
        slots[0].kv_k[0].fill(0x5A);
        let mut snap = SwaPrefixSnapshot {
            tokens: vec![1, 2, 3],
            swa_k: Vec::new(),
            swa_v: Vec::new(),
            mamba_conv: Vec::new(),
            mamba_ssm: Vec::new(),
            dflash_k: vec![vec![0u8; geom.ring_bytes]; 2],
            dflash_v: vec![vec![0u8; geom.ring_bytes]; 2],
            remote_snap_id: 0,
        };
        copy_dflash_slot_snapshot_to_host(&slots[0], &mut snap, |s, d| {
            d.copy_from_slice(s);
            Ok::<(), ()>(())
        })
        .unwrap();
        restore_dflash_slot_snapshot_from_host(&mut slots[1], &snap, |s, d| {
            d.copy_from_slice(s);
            Ok::<(), ()>(())
        })
        .unwrap();
        assert!(slots[1].kv_k[0].iter().all(|&b| b == 0x5A) && slots[1].ctx.len() == 3);
        let bufs = Dflash2CommonBufs::alloc(&HostAllocator, &cfg, geom, 8, false, 1)?;
        assert!(bufs.blk_gate.len() == 1 && bufs.byte_len() > 0);
        let mut q_row = [0.0_f32; 16];
        q_row[..4].fill(0.25);
        let draft = Dflash2DraftStep {
            anchor_tok: 1,
            draft_tokens: vec![2, 3, 4],
            proposal_q_rows: vec![q_row; 3],
        };
        let mut rng = 42;
        let verify = Dflash2VerifyHostInputs::prepare(&cfg, &draft, &mut rng);
        assert_eq!((verify.flat_q.len(), verify.rng_u.len()), (12, 8));
        let cb = Dflash2HostCodebooks {
            pred: vec![0u16; cfg.vocab_size * cfg.selector_rank],
            succ: vec![0u16; cfg.vocab_size * cfg.selector_rank],
        };
        assert_eq!(cb.host_bytes(), cfg.vocab_size * cfg.selector_rank * 4);
        assert_eq!(
            cb.walk_from_h_proj_bytes(
                &cfg,
                1,
                &[0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3],
                &[1.0; 12],
                &vec![0u8; geom.n_slots * cfg.selector_rank * 2],
                0.0,
                &mut rng,
            )
            .draft_tokens
            .len(),
            3
        );
        Ok(())
    }
}
