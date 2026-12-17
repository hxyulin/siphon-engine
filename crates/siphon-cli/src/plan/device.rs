//! The GPU the plan is for: its memory, and how much of it is free once Siphon has created
//! its CUDA context.

use std::process::Command;

use siphon::memory::CONTEXT_BYTES;

/// Memory of an RTX 5090 as nvidia-smi reports it, and what an idle one with a desktop
/// holds: 459 MiB reserved by the driver and 454 MiB in use.
const RTX_5090_TOTAL: usize = 32_607 << 20;
const RTX_5090_IDLE_HELD: usize = (459 + 454) << 20;

/// Streaming multiprocessors by device name, which nvidia-smi does not report. More specific
/// prefixes come first (e.g. `RTX 4090 D` before `RTX 4090`, `Ti SUPER` before `Ti`).
const SMS: [(&str, usize); 20] = [
    ("RTX PRO 6000 Blackwell", 188),
    ("RTX PRO 5000 Blackwell", 110),
    ("RTX PRO 4500 Blackwell", 82),
    ("RTX PRO 4000 Blackwell", 70),
    ("RTX 5090", 170),
    ("RTX 5080", 84),
    ("RTX 5070 Ti", 70),
    ("RTX 5070", 48),
    ("RTX 5060 Ti", 36),
    ("RTX 5060", 30),
    ("RTX 4090 D", 114),
    ("RTX 4090", 128),
    ("RTX 4080 SUPER", 80),
    ("RTX 4080", 76),
    ("RTX 4070 Ti SUPER", 66),
    ("RTX 4070 Ti", 60),
    ("RTX 4070 SUPER", 56),
    ("RTX 4070", 46),
    ("RTX 4060 Ti", 34),
    ("RTX 4060", 24),
];

/// The CUDA context by device name where it differs from `CONTEXT_BYTES`, the RTX 5090's:
/// measured as nvidia-smi's free memory less the free memory right after creating the
/// context. 392 MiB on Ada (`RTX 40*`) with driver 595.
const CONTEXTS: [(&str, usize); 1] = [("RTX 40", 392 << 20)];

/// The CUDA context of the device `name`.
fn context(name: &str) -> usize {
    CONTEXTS
        .iter()
        .find(|(prefix, _)| name.starts_with(prefix))
        .map_or(CONTEXT_BYTES, |&(_, bytes)| bytes)
}

/// The SM count of the device `name`, or the largest known for another device, since the
/// plan's buffers grow with it.
fn sms(name: &str) -> usize {
    SMS.iter()
        .find(|(prefix, _)| name.starts_with(prefix))
        .map_or(
            SMS.iter().map(|&(_, sms)| sms).max().unwrap_or(0),
            |&(_, sms)| sms,
        )
}

/// Where [`Device`]'s numbers come from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    NvidiaSmi,
    /// `--free`.
    Given,
    /// No nvidia-smi: an idle RTX 5090.
    Assumed,
}

#[derive(Clone, Debug)]
pub struct Device {
    pub name: String,
    /// Bytes on the device.
    pub total: usize,
    /// Bytes the driver reserves and other processes hold.
    pub others: usize,
    /// Bytes the CUDA context takes.
    pub context: usize,
    /// Bytes free once the CUDA context exists: what a plan must fit, as
    /// `siphon_runtime`'s `cuMemGetInfo` after creating the context reads it.
    pub free: usize,
    /// Streaming multiprocessors.
    pub sms: usize,
    /// Whether the device supports Blackwell's block-scaled MMA (`sm_120+`).
    pub block_scaled_mma: bool,
    pub source: Source,
}

impl Device {
    /// The first GPU nvidia-smi lists, or with `free` given, that much free memory on a
    /// device of the same size.
    pub fn detect(free: Option<usize>) -> anyhow::Result<Self> {
        let device = query().unwrap_or_else(|| Self {
            name: "RTX 5090".to_owned(),
            total: RTX_5090_TOTAL,
            others: RTX_5090_IDLE_HELD,
            context: CONTEXT_BYTES,
            free: RTX_5090_TOTAL - RTX_5090_IDLE_HELD - CONTEXT_BYTES,
            sms: sms("RTX 5090"),
            block_scaled_mma: true,
            source: Source::Assumed,
        });
        Ok(match free {
            Some(free) => Self {
                others: device.total.saturating_sub(
                    free.checked_add(device.context).ok_or_else(|| {
                        anyhow::anyhow!("--free plus the CUDA context is too large")
                    })?,
                ),
                free,
                source: Source::Given,
                ..device
            },
            None => device,
        })
    }
}

/// Asks nvidia-smi for the first GPU's name, memory (in MiB), and compute capability.
fn query() -> Option<Device> {
    let out = Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,memory.total,memory.reserved,memory.used,memory.free,compute_cap",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8(out.stdout).ok()?;
    let mut fields = text.lines().next()?.split(", ");
    let name = fields
        .next()?
        .trim()
        .trim_start_matches("NVIDIA ")
        .trim_start_matches("GeForce ");
    let mib = |s: Option<&str>| s?.trim().parse::<usize>().ok().map(|m| m << 20);
    let total = mib(fields.next())?;
    let reserved = mib(fields.next())?;
    let used = mib(fields.next())?;
    let free = mib(fields.next())?;
    let block_scaled_mma = fields
        .next()
        .and_then(|s| s.trim().split('.').next()?.parse::<u32>().ok())
        .is_some_and(|major| major >= 12);
    Some(Device {
        name: name.to_owned(),
        sms: sms(name),
        block_scaled_mma,
        total,
        others: reserved + used,
        context: context(name),
        free: free.saturating_sub(context(name)),
        source: Source::NvidiaSmi,
    })
}
