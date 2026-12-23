//! Cross-platform engine target descriptors and host GPU/CPU detection.

use std::{fmt, process::Command};

use anyhow::bail;
use laminar_core::dsl::TargetArch;
use serde::{Deserialize, Serialize};

/// High-level inference backend targeted by Laminar kernel emission or JIT compilation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum EngineBackend {
    /// NVIDIA CUDA (`.cu` -> `.cubin`).
    Cuda,
    /// AMD ROCm / HIP (`.hip` -> `.hsaco`).
    Rocm,
    /// Apple Silicon Metal / Metal 4.1 MPP (`.metal` -> `.metallib`).
    Metal,
    /// Cross-vendor Vulkan 1.3 compute (`.comp` GLSL 4.60 -> `.spv` SPIR-V).
    Vulkan,
    /// Multi-core CPU C++20 SIMD (`.cpp` NEON / AVX2 / AVX-512).
    Cpu,
}

impl EngineBackend {
    /// Parses a backend name (`"cuda"`, `"metal"`, `"vulkan"`, `"cpu"`).
    pub fn parse(raw: &str) -> anyhow::Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "cuda" => Ok(Self::Cuda),
            "rocm" | "hip" => Ok(Self::Rocm),
            "metal" => Ok(Self::Metal),
            "vulkan" | "vk" => Ok(Self::Vulkan),
            "cpu" => Ok(Self::Cpu),
            other => {
                bail!(
                    "unknown kernel backend `{other}`; expected cuda, rocm, metal, vulkan, or cpu"
                )
            }
        }
    }

    /// Lowercase identifier used in cache directories and CLI output.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cuda => "cuda",
            Self::Rocm => "rocm",
            Self::Metal => "metal",
            Self::Vulkan => "vulkan",
            Self::Cpu => "cpu",
        }
    }
}

impl fmt::Display for EngineBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// CPU SIMD ISA flavor for Laminar C++20 lowering.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CpuSimd {
    /// ARM64 NEON.
    Neon,
    /// x86-64 AVX2 + FMA.
    Avx2,
    /// x86-64 AVX-512F/VL.
    Avx512,
}

impl CpuSimd {
    /// Best default SIMD target for the current host CPU.
    #[must_use]
    pub const fn detect_host() -> Self {
        #[cfg(target_arch = "aarch64")]
        {
            Self::Neon
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            Self::Avx2
        }
    }

    /// Lowercase identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Neon => "neon",
            Self::Avx2 => "avx2",
            Self::Avx512 => "avx512",
        }
    }
}

/// Concrete hardware compilation target across all Siphon engines.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "backend", rename_all = "lowercase")]
pub enum EngineTarget {
    /// NVIDIA CUDA GPU architecture and compilation policy.
    Cuda {
        /// NVCC `--gpu-architecture` value (e.g. `"sm_120a"`, `"sm_121a"`, `"sm_89"`, `"sm_86"`, `"sm_80"`).
        arch: String,
        /// Whether 16-block thread-block clusters are enabled on GB202 Blackwell (`sm_120a`).
        cluster16: bool,
        /// Whether `--use_fast_math` is enabled.
        fast_math: bool,
    },
    /// AMD ROCm / HIP GPU architecture (e.g. `"gfx1201"` for RX 9070 XT).
    Rocm {
        /// HIP `--offload-arch` value (e.g. `"gfx1201"`).
        arch: String,
    },
    /// Apple Silicon Metal GPU (Metal 3.x / Metal 4.1 MPP).
    Metal,
    /// Vulkan 1.3 compute shader target (GLSL 4.60 + optional `VK_KHR_cooperative_matrix`).
    Vulkan,
    /// Multi-core CPU C++20 SIMD target.
    Cpu {
        /// Target SIMD instruction set.
        simd: CpuSimd,
    },
}

impl EngineTarget {
    /// Constructs a CUDA target from an `sm_*` architecture string with sensible defaults.
    #[must_use]
    pub fn cuda(arch: impl Into<String>, cluster16: bool, fast_math: bool) -> Self {
        let arch = arch.into();
        let cluster16 = if is_cluster16_cuda_arch(&arch) {
            cluster16
        } else {
            false
        };
        Self::Cuda {
            arch,
            cluster16,
            fast_math,
        }
    }

    /// Maps an `nvidia-smi` `(compute_cap, gpu_name)` probe result into a CUDA target.
    #[must_use]
    pub fn from_nvidia_probe(cc: &str, name: &str) -> Self {
        let arch = match cc.trim() {
            "8.0" => "sm_80".to_owned(),
            "8.6" => "sm_86".to_owned(),
            "8.9" => "sm_89".to_owned(),
            "12.0" => "sm_120a".to_owned(),
            "12.1" => "sm_121a".to_owned(),
            other => format!("sm_{}", other.replace('.', "")),
        };
        let cluster16 = is_cluster16_cuda_arch(&arch)
            && (name.contains("RTX 5090") || name.contains("RTX PRO 6000"));
        Self::Cuda {
            arch,
            cluster16,
            fast_math: false,
        }
    }

    /// Detects the best default target for the current host OS and hardware.
    #[must_use]
    pub fn detect_host() -> Self {
        #[cfg(target_os = "macos")]
        {
            Self::Metal
        }
        #[cfg(not(target_os = "macos"))]
        {
            if let Some((cc, name)) = detect_nvidia_gpu() {
                return Self::from_nvidia_probe(&cc, &name);
            }
            Self::Cpu {
                simd: CpuSimd::detect_host(),
            }
        }
    }

    /// Resolves an explicit backend choice (`"auto"`, `"cuda"`, `"metal"`, `"vulkan"`, `"cpu"`)
    /// plus optional architecture override (e.g., `"sm_89"` or `"avx512"`).
    pub fn resolve(backend: &str, arch_override: Option<&str>) -> anyhow::Result<Self> {
        let normalized = backend.trim().to_ascii_lowercase();
        if normalized == "auto" {
            let mut detected = Self::detect_host();
            if let (
                Self::Cuda {
                    arch, cluster16, ..
                },
                Some(ov),
            ) = (&mut detected, arch_override)
            {
                ov.clone_into(arch);
                if !is_cluster16_cuda_arch(arch) {
                    *cluster16 = false;
                }
            }
            return Ok(detected);
        }
        match EngineBackend::parse(&normalized)? {
            EngineBackend::Cuda => {
                let (arch, cluster16) = if let Some(ov) = arch_override {
                    (ov.to_owned(), is_cluster16_cuda_arch(ov))
                } else if let Self::Cuda {
                    arch, cluster16, ..
                } = Self::detect_host()
                {
                    (arch, cluster16)
                } else {
                    ("sm_120a".to_owned(), true)
                };
                Ok(Self::cuda(arch, cluster16, false))
            }
            EngineBackend::Rocm => Ok(Self::Rocm {
                arch: arch_override.unwrap_or("gfx1201").to_owned(),
            }),
            EngineBackend::Metal => Ok(Self::Metal),
            EngineBackend::Vulkan => Ok(Self::Vulkan),
            EngineBackend::Cpu => {
                let simd = match arch_override.map(str::to_ascii_lowercase).as_deref() {
                    Some("neon" | "aarch64") => CpuSimd::Neon,
                    Some("avx2") => CpuSimd::Avx2,
                    Some("avx512" | "avx-512") => CpuSimd::Avx512,
                    Some(other) => {
                        bail!("unknown CPU SIMD arch `{other}`; expected neon, avx2, or avx512")
                    }
                    None => CpuSimd::detect_host(),
                };
                Ok(Self::Cpu { simd })
            }
        }
    }

    /// Returns the coarse [`EngineBackend`] for this target.
    #[must_use]
    pub const fn backend(&self) -> EngineBackend {
        match self {
            Self::Cuda { .. } => EngineBackend::Cuda,
            Self::Rocm { .. } => EngineBackend::Rocm,
            Self::Metal => EngineBackend::Metal,
            Self::Vulkan => EngineBackend::Vulkan,
            Self::Cpu { .. } => EngineBackend::Cpu,
        }
    }

    /// Maps this engine target onto Laminar's lowering [`TargetArch`].
    #[must_use]
    pub fn to_laminar_arch(&self) -> TargetArch {
        match self {
            Self::Cuda { arch, .. } => cuda_arch_to_laminar(arch),
            Self::Rocm { .. } => TargetArch::RocmGfx1201,
            Self::Metal => TargetArch::Metal,
            Self::Vulkan => TargetArch::VulkanCoopMat,
            Self::Cpu { simd } => match simd {
                CpuSimd::Neon => TargetArch::CpuNeon,
                CpuSimd::Avx2 => TargetArch::CpuAvx2,
                CpuSimd::Avx512 => TargetArch::CpuAvx512,
            },
        }
    }

    /// Maps this engine target onto a Laminar [`laminar_core::target::TargetSpec`] for recipe
    /// resolution and hardware-aware tactic racing.
    #[must_use]
    pub fn to_laminar_target_spec(&self) -> laminar_core::target::TargetSpec {
        let arch = self.to_laminar_arch();
        let local = laminar_core::target::TargetSpec::detect_local();
        if local.arch == arch {
            local
        } else {
            laminar_core::target::TargetSpec::for_arch(arch)
        }
    }

    /// Stable filesystem-safe identifier used as cache subdirectory / key prefix.
    #[must_use]
    pub fn cache_key(&self) -> String {
        match self {
            Self::Cuda {
                arch,
                cluster16,
                fast_math,
            } => format!(
                "cuda-{arch}-c{}-fm{}",
                u8::from(*cluster16),
                u8::from(*fast_math)
            ),
            Self::Rocm { arch } => format!("rocm-{arch}"),
            Self::Metal => "metal".to_owned(),
            Self::Vulkan => "vulkan".to_owned(),
            Self::Cpu { simd } => format!("cpu-{}", simd.as_str()),
        }
    }

    /// Source file extension emitted for this target.
    #[must_use]
    pub const fn source_extension(&self) -> &'static str {
        match self {
            Self::Cuda { .. } => "cu",
            Self::Rocm { .. } => "hip",
            Self::Metal => "metal",
            Self::Vulkan => "comp",
            Self::Cpu { .. } => "cpp",
        }
    }

    /// Compiled artifact extension cached by JIT builds for this target.
    #[must_use]
    pub const fn artifact_extension(&self) -> &'static str {
        match self {
            Self::Cuda { .. } => "cubin",
            Self::Rocm { .. } => "hsaco",
            Self::Metal => "metallib",
            Self::Vulkan => "spv",
            Self::Cpu { .. } => "cpp",
        }
    }
}

/// Returns whether `arch` is a Blackwell `sm_120+` architecture (`sm_120a` or `sm_121a`).
#[must_use]
pub fn is_blackwell_cuda_arch(arch: &str) -> bool {
    matches!(arch, "sm_120a" | "sm_121a")
}

/// Returns whether `arch` supports 16-block thread-block clusters (GB202 `sm_120a` only).
#[must_use]
pub fn is_cluster16_cuda_arch(arch: &str) -> bool {
    arch == "sm_120a"
}

/// Maps an NVCC `sm_*` architecture string onto Laminar's [`TargetArch`].
#[must_use]
pub fn cuda_arch_to_laminar(arch: &str) -> TargetArch {
    match arch {
        "sm_75" => TargetArch::CudaSm75,
        "sm_80" => TargetArch::CudaSm80,
        "sm_86" => TargetArch::CudaSm86,
        "sm_89" => TargetArch::CudaSm89,
        "sm_90a" | "sm_90" => TargetArch::CudaSm90a,
        "sm_121a" | "sm_121" => TargetArch::CudaSm121a,
        _ => TargetArch::CudaSm120a,
    }
}

/// Probes the first local NVIDIA GPU via `nvidia-smi`, returning `(compute_cap, gpu_name)`.
#[must_use]
pub fn detect_nvidia_gpu() -> Option<(String, String)> {
    let out = Command::new("nvidia-smi")
        .args(["--query-gpu=compute_cap,name", "--format=csv,noheader"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8(out.stdout).ok()?;
    let line = text.lines().next()?.trim();
    let (cc, name) = line.split_once(',')?;
    Some((cc.trim().to_owned(), name.trim().to_owned()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dgx_spark_gb10_maps_to_sm_121a_without_cluster16() {
        let target = EngineTarget::from_nvidia_probe("12.1", "NVIDIA GB10");
        assert_eq!(
            target,
            EngineTarget::Cuda {
                arch: "sm_121a".to_owned(),
                cluster16: false,
                fast_math: false,
            }
        );
        assert_eq!(target.to_laminar_arch(), TargetArch::CudaSm121a);
        assert!(is_blackwell_cuda_arch("sm_121a"));
        assert!(!is_cluster16_cuda_arch("sm_121a"));

        // Explicit constructor and resolver must keep cluster16 disabled on sm_121a.
        assert_eq!(
            EngineTarget::cuda("sm_121a", true, false),
            EngineTarget::Cuda {
                arch: "sm_121a".to_owned(),
                cluster16: false,
                fast_math: false,
            }
        );
        assert_eq!(
            EngineTarget::resolve("cuda", Some("sm_121a")).expect("resolve sm_121a"),
            EngineTarget::Cuda {
                arch: "sm_121a".to_owned(),
                cluster16: false,
                fast_math: false,
            }
        );
    }

    #[test]
    fn cuda_arch_to_laminar_maps_sm_121_and_sm_120_distinctly() {
        assert_eq!(cuda_arch_to_laminar("sm_121a"), TargetArch::CudaSm121a);
        assert_eq!(cuda_arch_to_laminar("sm_121"), TargetArch::CudaSm121a);
        assert_eq!(cuda_arch_to_laminar("sm_120a"), TargetArch::CudaSm120a);
        assert_eq!(cuda_arch_to_laminar("sm_89"), TargetArch::CudaSm89);

        let rtx5090 = EngineTarget::from_nvidia_probe("12.0", "NVIDIA GeForce RTX 5090");
        assert_eq!(
            rtx5090,
            EngineTarget::Cuda {
                arch: "sm_120a".to_owned(),
                cluster16: true,
                fast_math: false,
            }
        );
        assert!(is_blackwell_cuda_arch("sm_120a"));
        assert!(is_cluster16_cuda_arch("sm_120a"));
    }
}
