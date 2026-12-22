//! Gated hardware GPU-timestamp phase profiler for DeepSeek-V4.1 Metal (`SIPHON_METAL_PROFILE`).
//!
//! Zero overhead when `SIPHON_METAL_PROFILE` is unset.
//! - `SIPHON_METAL_PROFILE=1`: splits each layer into fine-grained Metal command buffers and
//!   measures exact hardware `MTLCommandBuffer.GPUEndTime - GPUStartTime` per phase.
//! - `SIPHON_METAL_PROFILE=gpu`: keeps the single batched command buffer intact and reports
//!   total hardware GPU time vs wall-clock time.

use std::collections::BTreeMap;

use anyhow::Result;

use crate::metal::device::{MetalCmdEncoder, MetalDevice};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum MetalProfileMode {
    Off,
    GpuTotal,
    PerPhase,
}

impl MetalProfileMode {
    #[must_use]
    pub(super) fn from_env() -> Self {
        match std::env::var("SIPHON_METAL_PROFILE").ok().as_deref() {
            Some("1" | "phases" | "phase") => Self::PerPhase,
            Some("gpu" | "total") => Self::GpuTotal,
            _ => Self::Off,
        }
    }
}

pub(super) struct MetalPhaseProfiler {
    mode: MetalProfileMode,
    use_serial: bool,
    buckets: BTreeMap<String, (u64, f64)>,
}

impl MetalPhaseProfiler {
    #[must_use]
    pub(super) fn new(mode: MetalProfileMode, use_serial: bool) -> Self {
        Self {
            mode,
            use_serial,
            buckets: BTreeMap::new(),
        }
    }

    #[must_use]
    pub(super) const fn is_per_phase(&self) -> bool {
        matches!(self.mode, MetalProfileMode::PerPhase)
    }

    #[must_use]
    pub(super) const fn is_gpu_total(&self) -> bool {
        matches!(self.mode, MetalProfileMode::GpuTotal)
    }

    /// When in `PerPhase` mode, commits `cmd`, records hardware GPU microseconds into `label`,
    /// and replaces `*cmd` with a fresh encoder. No-op otherwise.
    pub(super) fn mark(
        &mut self,
        dev: &MetalDevice,
        cmd: &mut MetalCmdEncoder,
        label: &str,
    ) -> Result<()> {
        if !self.is_per_phase() {
            return Ok(());
        }
        let next = if self.use_serial {
            dev.begin_cmd()?
        } else {
            dev.begin_cmd_concurrent()?
        };
        let prev = std::mem::replace(cmd, next);
        let gpu_us = prev.commit_and_wait_gpu_secs()? * 1.0e6;
        let entry = self.buckets.entry(label.to_owned()).or_insert((0, 0.0));
        entry.0 += 1;
        entry.1 += gpu_us;
        Ok(())
    }

    pub(super) fn report(&self, start_pos: usize, seq_len: usize, n_layers: usize) {
        if !self.is_per_phase() || self.buckets.is_empty() {
            return;
        }
        let total_us: f64 = self.buckets.values().map(|&(_, us)| us).sum();
        let inv_l = 1.0 / (n_layers.max(1) as f64);
        eprintln!(
            "\n=== [SIPHON_METAL_PROFILE] pos={start_pos} T={seq_len} layers={n_layers} total_gpu={:.2} us ({:.2} us/L) ===",
            total_us,
            total_us * inv_l
        );
        for (name, &(cnt, us)) in &self.buckets {
            let pct = if total_us > 0.0 {
                100.0 * us / total_us
            } else {
                0.0
            };
            eprintln!(
                "  {name:<32} calls={cnt:>4}  total={us:>8.1} us  per_call={:>6.2} us  per_L={:>6.2} us  ({pct:>5.1}%)",
                us / (cnt.max(1) as f64),
                us * inv_l,
            );
        }
    }
}
