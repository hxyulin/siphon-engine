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
const SMS: [(&str, usize); 22] = [
    ("RTX PRO 6000 Blackwell", 188),
    ("RTX PRO 5000 Blackwell", 110),
    ("RTX PRO 4500 Blackwell", 82),
    ("RTX PRO 4000 Blackwell", 70),
    ("GB10", 48),
    ("DGX Spark", 48),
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

/// Parses Linux `/proc/meminfo` for `(MemTotal, MemAvailable)` in bytes.
fn parse_proc_meminfo(text: &str) -> Option<(usize, usize)> {
    let mut total_kib = None;
    let mut avail_kib = None;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            total_kib = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse::<usize>().ok());
        } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
            avail_kib = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse::<usize>().ok());
        }
        if total_kib.is_some() && avail_kib.is_some() {
            break;
        }
    }
    Some((
        total_kib?.saturating_mul(1024),
        avail_kib?.saturating_mul(1024),
    ))
}

/// Parses one `nvidia-smi` CSV line, falling back to Linux `/proc/meminfo` when memory fields
/// are reported as `[N/A]` (e.g. unified-memory DGX Spark GB10).
fn parse_nvidia_smi_line(
    line: &str,
    meminfo_fallback: impl FnOnce() -> Option<String>,
) -> Option<Device> {
    let mut fields = line.split(',');
    let name = fields
        .next()?
        .trim()
        .trim_start_matches("NVIDIA ")
        .trim_start_matches("GeForce ");
    let mib = |s: Option<&str>| s?.trim().parse::<usize>().ok().map(|m| m << 20);
    let total_field = fields.next();
    let reserved_field = fields.next();
    let used_field = fields.next();
    let free_field = fields.next();
    let cc_field = fields.next();

    let (total, others, free) = if let (Some(total), Some(reserved), Some(used), Some(free)) = (
        mib(total_field),
        mib(reserved_field),
        mib(used_field),
        mib(free_field),
    ) {
        (total, reserved + used, free)
    } else {
        let meminfo = meminfo_fallback()?;
        let (sys_total, sys_avail) = parse_proc_meminfo(&meminfo)?;
        let others = sys_total.saturating_sub(sys_avail);
        (sys_total, others, sys_avail)
    };

    let block_scaled_mma = cc_field
        .and_then(|s| s.trim().split('.').next()?.parse::<u32>().ok())
        .is_some_and(|major| major >= 12);
    let ctx = context(name);
    Some(Device {
        name: name.to_owned(),
        sms: sms(name),
        block_scaled_mma,
        total,
        others,
        context: ctx,
        free: free.saturating_sub(ctx),
        source: Source::NvidiaSmi,
    })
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
    let line = text.lines().next()?;
    parse_nvidia_smi_line(line, || std::fs::read_to_string("/proc/meminfo").ok())
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE_MEMINFO: &str = "\
MemTotal:       131072000 kB
MemFree:         20000000 kB
MemAvailable:   120000000 kB
Buffers:          1000000 kB
";

    #[test]
    fn gb10_and_dgx_spark_report_48_sms() {
        assert_eq!(sms("GB10"), 48);
        assert_eq!(sms("DGX Spark"), 48);
        assert_eq!(sms("RTX 5090"), 170);
    }

    #[test]
    fn gb10_na_memory_falls_back_to_proc_meminfo() {
        let line = "NVIDIA GB10, [N/A], [N/A], [N/A], [N/A], 12.1";
        let dev = parse_nvidia_smi_line(line, || Some(SAMPLE_MEMINFO.to_owned()))
            .expect("GB10 unified memory should parse via /proc/meminfo");
        assert_eq!(dev.name, "GB10");
        assert_eq!(dev.sms, 48);
        assert!(dev.block_scaled_mma);
        assert_eq!(dev.source, Source::NvidiaSmi);
        assert_eq!(dev.total, 131_072_000 * 1024);
        assert_eq!(dev.others, (131_072_000 - 120_000_000) * 1024);
        assert_eq!(dev.free, (120_000_000 * 1024) - CONTEXT_BYTES);
    }

    #[test]
    fn discrete_gpu_uses_nvidia_smi_memory_without_meminfo() {
        let line = "NVIDIA GeForce RTX 5090, 32607, 459, 454, 31694, 12.0";
        let dev = parse_nvidia_smi_line(line, || {
            panic!("meminfo fallback should not be called for discrete GPUs")
        })
        .expect("RTX 5090 should parse directly");
        assert_eq!(dev.name, "RTX 5090");
        assert_eq!(dev.sms, 170);
        assert!(dev.block_scaled_mma);
        assert_eq!(dev.total, 32_607 << 20);
        assert_eq!(dev.others, (459 + 454) << 20);
        assert_eq!(dev.free, (31_694 << 20) - CONTEXT_BYTES);
    }
}
