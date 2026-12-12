//! Orthogonal RDMA KV-cache transfer and Tensor/Expert-Parallel collective layer for Siphon.
//!
//! `siphon-comm` cleanly decouples distributed communication from compute backends (`siphon-cuda`,
//! `siphon-mlx`, `siphon-vulkan`, CPU):
//! - [`probe`]: zero-hard-link `dlopen` discovery of `libibverbs`, UCX, NCCL, NIXL, Intel oneCCL,
//!   and macOS Thunderbolt 5 RDMA.
//! - [`kv`]: [`KvTransport`] trait with working [`LoopbackKvTransport`] and [`TcpKvTransport`].
//! - [`collective`]: [`CollectiveComm`] trait with working [`InProcessCollectiveGroup`] and
//!   [`TcpCollectiveComm`].
//! - [`graph_exec`]: [`DistributedGraphBackend`] executing `siphon-graph` [`OpKind::AllReduce`]
//!   and [`OpKind::KvTransfer`] nodes.

pub mod collective;
pub mod graph_exec;
pub mod kv;
pub mod probe;

pub use collective::{
    CollectiveComm, InProcessCollectiveGroup, ReduceOp, TcpCollectiveComm, TcpCollectiveListener,
};
pub use graph_exec::{DistributedGraphBackend, KvTransferBinding, build_tp_swiglu_graph};
pub use kv::{
    DEFAULT_KV_ALIGNMENT, KvTransport, LoopbackKvTransport, MemoryDomain, RegionId, RemoteKey,
    TcpKvTransport, TransferId, TransferStatus,
};
pub use probe::{
    CollectiveKind, CommInventory, KvTransportKind, LibraryProbe, probe_comm_inventory,
};
