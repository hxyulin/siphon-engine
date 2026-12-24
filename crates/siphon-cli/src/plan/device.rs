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
const SMS: [(&str, usize); 31] = [
    ("B300", 160),
    ("GB300", 160),
    ("B200", 148),
    ("GB200", 148),
    ("H200", 132),
    ("H100 SXM", 132),
    ("H100 PCIe", 114),
    ("H100", 132),
    ("A100", 108),
    ("L40S", 142),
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
];

/// Preset hardware profile for datacenter & workstation GPUs used by `siphon plan --gpu <PROFILE>`
/// and `--peer-specs` sizing (e.g., Vast.ai / cloud cluster capacity planning without local hardware).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GpuHardwareProfile {
    /// Canonical lowercase CLI identifier (e.g. `"h200-sxm"`, `"b200-sxm"`).
    pub id: &'static str,
    /// Human-readable GPU product name.
    pub name: &'static str,
    /// Target CUDA architecture (`"sm_80"`, `"sm_90a"`, `"sm_100a"`, `"sm_120a"`).
    pub arch: &'static str,
    /// Total VRAM capacity in GiB (`1 GiB = 2^30` bytes).
    pub vram_gib: usize,
    /// Peak HBM / GDDR memory bandwidth in GB/s.
    pub bandwidth_gb_s: f64,
    /// Streaming multiprocessor count.
    pub sms: usize,
    /// Whether `sm_120a`-style `mma.sync.kind::mxf4nvf4.block_scale` is supported (`sm_120+` only).
    pub block_scaled_mma: bool,
    /// Whether hardware FP8 Tensor Cores are supported (`sm_89+`).
    pub supports_fp8: bool,
    /// Whether Programmatic Dependent Launch (`griddepcontrol`) is supported (`sm_90a+`).
    pub supports_pdl: bool,
}

impl GpuHardwareProfile {
    /// Total VRAM in bytes (`vram_gib << 30`).
    #[must_use]
    pub const fn total_bytes(&self) -> usize {
        self.vram_gib << 30
    }
}

/// Built-in datacenter & workstation GPU hardware profiles for offline & cloud (`Vast.ai`) sizing.
pub const DATACENTER_GPU_PROFILES: &[GpuHardwareProfile] = &[
    GpuHardwareProfile {
        id: "a100-80gb",
        name: "A100-80GB",
        arch: "sm_80",
        vram_gib: 80,
        bandwidth_gb_s: 2000.0,
        sms: 108,
        block_scaled_mma: false,
        supports_fp8: false,
        supports_pdl: false,
    },
    GpuHardwareProfile {
        id: "h100-sxm",
        name: "H100-SXM",
        arch: "sm_90a",
        vram_gib: 80,
        bandwidth_gb_s: 3350.0,
        sms: 132,
        block_scaled_mma: false,
        supports_fp8: true,
        supports_pdl: true,
    },
    GpuHardwareProfile {
        id: "h200-sxm",
        name: "H200-SXM",
        arch: "sm_90a",
        vram_gib: 141,
        bandwidth_gb_s: 4800.0,
        sms: 132,
        block_scaled_mma: false,
        supports_fp8: true,
        supports_pdl: true,
    },
    GpuHardwareProfile {
        id: "b200-sxm",
        name: "B200-SXM",
        arch: "sm_100a",
        vram_gib: 180,
        bandwidth_gb_s: 8000.0,
        sms: 148,
        block_scaled_mma: false,
        supports_fp8: true,
        supports_pdl: true,
    },
    GpuHardwareProfile {
        id: "rtx-pro-6000",
        name: "RTX PRO 6000 Blackwell",
        arch: "sm_120a",
        vram_gib: 96,
        bandwidth_gb_s: 1800.0,
        sms: 188,
        block_scaled_mma: true,
        supports_fp8: true,
        supports_pdl: true,
    },
];

/// Looks up a built-in [`GpuHardwareProfile`] by case-insensitive name or alias
/// (e.g. `"a100-80gb"`, `"h100-sxm"`, `"h200-sxm"`, `"b200-sxm"`, `"rtx-pro-6000"`).
#[must_use]
pub fn lookup_gpu_profile(raw: &str) -> Option<&'static GpuHardwareProfile> {
    let norm: String = raw
        .trim()
        .to_ascii_lowercase()
        .chars()
        .filter(char::is_ascii_alphanumeric)
        .collect();
    let canonical = match norm.as_str() {
        "a100" | "a10080gb" | "a10080g" | "a100sxm" | "a100sxm4" | "a100sxm480gb" => "a100-80gb",
        "h100" | "h100sxm" | "h100sxm5" | "h10080gb" | "h10080g" => "h100-sxm",
        "h200" | "h200sxm" | "h200141gb" | "h200141g" => "h200-sxm",
        "b200" | "b200sxm" | "b200180gb" | "b200180g" | "gb200" => "b200-sxm",
        "rtxpro6000" | "rtxpro6000blackwell" | "pro6000" | "pro6000blackwell" | "rtx6000pro" => {
            "rtx-pro-6000"
        }
        _ => return None,
    };
    DATACENTER_GPU_PROFILES.iter().find(|p| p.id == canonical)
}

/// Parses an optional `<COUNT>x<PROFILE>` GPU specification (e.g. `"h200-sxm"` -> `(1, H200)`,
/// `"8xH100-SXM"` -> `(8, H100)`).
pub fn parse_gpu_profile_spec(raw: &str) -> anyhow::Result<(usize, &'static GpuHardwareProfile)> {
    let trimmed = raw.trim();
    if let Some((count_str, rest)) = trimmed.split_once(['x', 'X'])
        && !count_str.is_empty()
        && count_str.chars().all(|c| c.is_ascii_digit())
        && let Some(profile) = lookup_gpu_profile(rest)
    {
        let count: usize = count_str
            .parse()
            .map_err(|_| anyhow::anyhow!("invalid GPU count `{count_str}` in `{trimmed}`"))?;
        anyhow::ensure!(count >= 1, "GPU count in `{trimmed}` must be >= 1");
        return Ok((count, profile));
    }
    if let Some(profile) = lookup_gpu_profile(trimmed) {
        return Ok((1, profile));
    }
    let available: Vec<&str> = DATACENTER_GPU_PROFILES.iter().map(|p| p.id).collect();
    anyhow::bail!(
        "unknown GPU profile `{trimmed}`; expected one of: {} (optionally prefixed with `Nx`, e.g. `8xh100-sxm`)",
        available.join(", ")
    );
}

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
    /// Builds a [`Device`] from a built-in datacenter/workstation [`GpuHardwareProfile`].
    pub fn from_profile(profile: &GpuHardwareProfile, free: Option<usize>) -> anyhow::Result<Self> {
        let total = profile.total_bytes();
        let ctx = context(profile.name);
        let base = Self {
            name: format!("{} ({})", profile.name, profile.arch),
            total,
            others: 0,
            context: ctx,
            free: total.saturating_sub(ctx),
            sms: profile.sms,
            block_scaled_mma: profile.block_scaled_mma,
            source: Source::Given,
        };
        Ok(match free {
            Some(free) => Self {
                others: base.total.saturating_sub(
                    free.checked_add(base.context).ok_or_else(|| {
                        anyhow::anyhow!("--free plus the CUDA context is too large")
                    })?,
                ),
                free,
                ..base
            },
            None => base,
        })
    }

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
        .is_some_and(|major| major == 12);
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

    #[test]
    fn datacenter_gpu_profiles_cover_a100_h100_h200_b200_and_rtx_pro_6000() {
        let a100 = lookup_gpu_profile("A100-80GB").expect("A100-80GB profile");
        assert_eq!(a100.arch, "sm_80");
        assert_eq!(a100.vram_gib, 80);
        assert!((a100.bandwidth_gb_s - 2000.0).abs() < 1e-6);
        assert!(!a100.supports_fp8);
        assert!(!a100.supports_pdl);
        assert!(!a100.block_scaled_mma);

        let h100 = lookup_gpu_profile("H100-SXM").expect("H100-SXM profile");
        assert_eq!(h100.arch, "sm_90a");
        assert_eq!(h100.vram_gib, 80);
        assert!((h100.bandwidth_gb_s - 3350.0).abs() < 1e-6);
        assert!(h100.supports_fp8);
        assert!(h100.supports_pdl);
        assert!(!h100.block_scaled_mma);

        let h200 = lookup_gpu_profile("H200-SXM").expect("H200-SXM profile");
        assert_eq!(h200.arch, "sm_90a");
        assert_eq!(h200.vram_gib, 141);
        assert!((h200.bandwidth_gb_s - 4800.0).abs() < 1e-6);
        assert!(h200.supports_fp8);
        assert!(h200.supports_pdl);
        assert!(!h200.block_scaled_mma);

        let b200 = lookup_gpu_profile("B200-SXM").expect("B200-SXM profile");
        assert_eq!(b200.arch, "sm_100a");
        assert_eq!(b200.vram_gib, 180);
        assert!((b200.bandwidth_gb_s - 8000.0).abs() < 1e-6);
        assert!(b200.supports_fp8);
        assert!(b200.supports_pdl);
        assert!(!b200.block_scaled_mma);

        let pro6000 =
            lookup_gpu_profile("RTX PRO 6000 Blackwell").expect("RTX PRO 6000 Blackwell profile");
        assert_eq!(pro6000.arch, "sm_120a");
        assert_eq!(pro6000.vram_gib, 96);
        assert!((pro6000.bandwidth_gb_s - 1800.0).abs() < 1e-6);
        assert!(pro6000.supports_fp8);
        assert!(pro6000.supports_pdl);
        assert!(pro6000.block_scaled_mma);

        let (count, parsed) = parse_gpu_profile_spec("8xH100-SXM").expect("8xH100-SXM");
        assert_eq!(count, 8);
        assert_eq!(parsed.id, "h100-sxm");

        let dev = Device::from_profile(b200, None).expect("B200 device");
        assert_eq!(dev.total, 180 << 30);
        assert_eq!(dev.sms, 148);
        assert!(!dev.block_scaled_mma);
    }
}
