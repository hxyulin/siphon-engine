//! Zero-hard-link runtime probing for native RDMA and collective libraries.
//!
//! Uses `libloading` (`dlopen`) and macOS framework/TBD path checks to discover what
//! high-speed transports are installed on the current host without ever linking against
//! optional vendor libraries at build time.

use std::{fmt, path::Path};

use libloading::Library;
use serde::{Deserialize, Serialize};

/// Available disaggregated KV-cache transfer transport kinds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum KvTransportKind {
    /// NVIDIA NIXL (NVIDIA Inference Xfer Library) zero-copy KV transfer.
    Nixl,
    /// InfiniBand / RoCEv2 RDMA via `libibverbs`.
    InfiniBandRdma,
    /// Unified Communication X (`libucp`) RDMA/SHM transport.
    Ucx,
    /// macOS Tahoe Thunderbolt 5 RDMA (`RDMA.framework` / `librdma`).
    MacOsThunderboltRdma,
    /// Portable framed TCP socket fallback (always available).
    Tcp,
    /// In-process registered-memory loopback copy (always available).
    Loopback,
}

impl KvTransportKind {
    /// Short lowercase identifier for CLI and JSON telemetry.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Nixl => "nixl",
            Self::InfiniBandRdma => "ibverbs",
            Self::Ucx => "ucx",
            Self::MacOsThunderboltRdma => "macos-tb5-rdma",
            Self::Tcp => "tcp",
            Self::Loopback => "loopback",
        }
    }
}

impl fmt::Display for KvTransportKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// Available tensor-parallel / expert-parallel collective backends.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CollectiveKind {
    /// NVIDIA Collective Communications Library (`libnccl`).
    Nccl,
    /// Intel oneAPI Collective Communications Library (`libccl`).
    OneCcl,
    /// Unified Communication X (`libucp`) collectives.
    Ucx,
    /// Multi-rank TCP socket collectives (always available).
    Tcp,
    /// Multi-threaded in-process shared-memory rendezvous (always available).
    InProcess,
}

impl CollectiveKind {
    /// Short lowercase identifier for CLI and JSON telemetry.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Nccl => "nccl",
            Self::OneCcl => "oneccl",
            Self::Ucx => "ucx",
            Self::Tcp => "tcp",
            Self::InProcess => "in-process",
        }
    }
}

impl fmt::Display for CollectiveKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// Result of probing a single native communication library via `dlopen` or framework lookup.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LibraryProbe {
    /// Logical library name (e.g. `"ibverbs"`, `"nccl"`).
    pub name: String,
    /// Shared library / framework candidate names attempted.
    pub candidates: Vec<String>,
    /// Whether any candidate was successfully loaded or located on this host.
    pub available: bool,
    /// Candidate name or path that succeeded, if any.
    pub resolved: Option<String>,
}

/// Complete inventory of native RDMA and collective libraries detected on this host.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommInventory {
    /// Operating system reported by `std::env::consts::OS`.
    pub host_os: String,
    /// CPU architecture reported by `std::env::consts::ARCH`.
    pub host_arch: String,
    /// InfiniBand / RoCEv2 `libibverbs` probe.
    pub ibverbs: LibraryProbe,
    /// UCX `libucp` probe.
    pub ucx: LibraryProbe,
    /// NVIDIA NCCL `libnccl` probe.
    pub nccl: LibraryProbe,
    /// NVIDIA NIXL `libnixl` probe.
    pub nixl: LibraryProbe,
    /// Intel oneCCL `libccl` probe.
    pub oneccl: LibraryProbe,
    /// macOS Thunderbolt 5 RDMA (`librdma.tbd` / `RDMA.framework`) probe.
    pub macos_rdma: LibraryProbe,
    /// Ordered list of available KV-cache transports (highest preference first).
    pub available_kv_transports: Vec<KvTransportKind>,
    /// Ordered list of available collective backends (highest preference first).
    pub available_collectives: Vec<CollectiveKind>,
    /// Recommended KV-cache transport for this host.
    pub recommended_kv_transport: KvTransportKind,
    /// Recommended collective communication backend for this host.
    pub recommended_collective: CollectiveKind,
}

fn probe_dlopen(name: &str, candidates: &[&str]) -> LibraryProbe {
    let mut resolved = None;
    for &candidate in candidates {
        // SAFETY: `Library::new` invokes the OS dynamic loader (`dlopen`) on a well-known
        // system communication library name and drops the handle immediately on success.
        let loaded = unsafe { Library::new(candidate) };
        if let Ok(lib) = loaded {
            drop(lib);
            resolved = Some(candidate.to_owned());
            break;
        }
    }
    LibraryProbe {
        name: name.to_owned(),
        candidates: candidates.iter().map(|&s| s.to_owned()).collect(),
        available: resolved.is_some(),
        resolved,
    }
}

fn probe_macos_rdma() -> LibraryProbe {
    const CANDIDATES: &[&str] = &[
        "/System/Library/Frameworks/RDMA.framework/RDMA",
        "/System/Library/Frameworks/RDMA.framework",
        "/usr/lib/librdma.dylib",
        "/usr/lib/librdma.tbd",
    ];
    let mut resolved = None;
    if cfg!(target_os = "macos") {
        for &candidate in CANDIDATES {
            let is_dylib = Path::new(candidate)
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("dylib"));
            if is_dylib || candidate.ends_with("/RDMA") {
                // SAFETY: `Library::new` probes the system RDMA library/framework if present.
                if let Ok(lib) = unsafe { Library::new(candidate) } {
                    drop(lib);
                    resolved = Some(candidate.to_owned());
                    break;
                }
            }
            if Path::new(candidate).exists() {
                resolved = Some(candidate.to_owned());
                break;
            }
        }
    }
    LibraryProbe {
        name: "macos-rdma".to_owned(),
        candidates: CANDIDATES.iter().map(|&s| s.to_owned()).collect(),
        available: resolved.is_some(),
        resolved,
    }
}

/// Probes the current host for optional native RDMA and collective libraries without failing
/// when libraries are absent.
#[must_use]
pub fn probe_comm_inventory() -> CommInventory {
    let ibverbs = probe_dlopen("ibverbs", &["libibverbs.so.1", "libibverbs.so"]);
    let ucx = probe_dlopen("ucx", &["libucp.so.0", "libucp.so"]);
    let nccl = probe_dlopen("nccl", &["libnccl.so.2", "libnccl.so"]);
    let nixl = probe_dlopen("nixl", &["libnixl.so", "libnixl.so.0"]);
    let oneccl = probe_dlopen("oneccl", &["libccl.so.1", "libccl.so"]);
    let macos_rdma = probe_macos_rdma();

    let mut available_kv_transports = Vec::new();
    if nixl.available {
        available_kv_transports.push(KvTransportKind::Nixl);
    }
    if ibverbs.available {
        available_kv_transports.push(KvTransportKind::InfiniBandRdma);
    }
    if ucx.available {
        available_kv_transports.push(KvTransportKind::Ucx);
    }
    if macos_rdma.available {
        available_kv_transports.push(KvTransportKind::MacOsThunderboltRdma);
    }
    available_kv_transports.push(KvTransportKind::Tcp);
    available_kv_transports.push(KvTransportKind::Loopback);

    let mut available_collectives = Vec::new();
    if nccl.available {
        available_collectives.push(CollectiveKind::Nccl);
    }
    if oneccl.available {
        available_collectives.push(CollectiveKind::OneCcl);
    }
    if ucx.available {
        available_collectives.push(CollectiveKind::Ucx);
    }
    available_collectives.push(CollectiveKind::Tcp);
    available_collectives.push(CollectiveKind::InProcess);

    let recommended_kv_transport = available_kv_transports[0];
    let recommended_collective = available_collectives[0];

    CommInventory {
        host_os: std::env::consts::OS.to_owned(),
        host_arch: std::env::consts::ARCH.to_owned(),
        ibverbs,
        ucx,
        nccl,
        nixl,
        oneccl,
        macos_rdma,
        available_kv_transports,
        available_collectives,
        recommended_kv_transport,
        recommended_collective,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_inventory_always_includes_tcp_and_loopback() {
        let inv = probe_comm_inventory();
        let json = serde_json::to_string_pretty(&inv).expect("CommInventory must serialize");
        println!("[siphon-comm probe]\n{json}");
        assert!(inv.available_kv_transports.contains(&KvTransportKind::Tcp));
        assert!(
            inv.available_kv_transports
                .contains(&KvTransportKind::Loopback)
        );
        assert!(inv.available_collectives.contains(&CollectiveKind::Tcp));
        assert!(
            inv.available_collectives
                .contains(&CollectiveKind::InProcess)
        );
        assert_eq!(inv.host_os, std::env::consts::OS);
        assert_eq!(inv.host_arch, std::env::consts::ARCH);
    }
}
