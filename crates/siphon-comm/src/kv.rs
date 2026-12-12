//! Disaggregated KV-cache transport abstraction ([`KvTransport`]) and portable
//! loopback & framed TCP implementations.
//!
//! Models RDMA memory-region registration (`ibv_reg_mr` / NIXL / UCX semantics) with
//! opaque [`RegionId`] handles, [`RemoteKey`] descriptors, and asynchronous-style
//! [`TransferId`] completion polling.

use std::{
    collections::HashMap,
    io::{Read as _, Write as _},
    net::{SocketAddr, TcpListener, TcpStream},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    thread::{self, JoinHandle},
    time::Duration,
};

use anyhow::{Context as _, Result, ensure};
use serde::{Deserialize, Serialize};

use crate::probe::KvTransportKind;

/// Default alignment requirement (in bytes) for KV-page transfer offsets in [`LoopbackKvTransport`].
pub const DEFAULT_KV_ALIGNMENT: usize = 4;

/// Physical memory domain of a registered KV-cache region.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MemoryDomain {
    /// Page-locked host RAM (`mlock` / `cuMemHostAlloc`).
    HostPinned,
    /// NVIDIA CUDA device memory on GPU ordinal `usize`.
    CudaDevice(usize),
    /// Apple Silicon unified Metal shared buffer.
    MetalShared,
    /// Vulkan device-local / host-visible memory on device ordinal `usize`.
    VulkanDevice(usize),
}

/// Opaque local handle for a registered memory region.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RegionId(pub u64);

/// Remote memory-region descriptor exchanged out-of-band between prefill and decode peers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RemoteKey {
    /// Region identifier on the owning peer.
    pub region_id: RegionId,
    /// Virtual/device base address of the registered buffer.
    pub addr: u64,
    /// Total registered length in bytes.
    pub len: usize,
    /// Authorization key (`rkey`) validated before remote writes.
    pub rkey: u64,
}

/// Opaque identifier returned by [`KvTransport::write_kv_pages`] and polled via [`KvTransport::poll`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TransferId(pub u64);

/// Completion state of a KV-page write transfer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum TransferStatus {
    /// Transfer is still in flight.
    Pending,
    /// Transfer completed and payload is visible in the destination region.
    Completed,
    /// Transfer failed with an error diagnostic.
    Failed(String),
}

/// Disaggregated KV-cache RDMA/socket transfer contract.
pub trait KvTransport {
    /// Underlying transport backend kind.
    fn kind(&self) -> KvTransportKind;

    /// Registers a caller-owned memory buffer `[ptr, ptr + len)` for KV-page transfers.
    ///
    /// The caller must keep the backing allocation valid and live until
    /// [`Self::unregister_region`] is called (or the transport is dropped).
    fn register_region(
        &mut self,
        ptr: *mut u8,
        len: usize,
        domain: MemoryDomain,
    ) -> Result<RemoteKey>;

    /// Unregisters a previously registered memory region.
    fn unregister_region(&mut self, region_id: RegionId) -> Result<()>;

    /// Initiates a one-sided write of `len` bytes from `local_region + local_offset` into
    /// `remote + remote_offset`.
    fn write_kv_pages(
        &mut self,
        local_region: RegionId,
        local_offset: usize,
        remote: RemoteKey,
        remote_offset: usize,
        len: usize,
    ) -> Result<TransferId>;

    /// Queries the completion state of transfer `id`.
    fn poll(&mut self, id: TransferId) -> Result<TransferStatus>;
}

#[derive(Debug, Clone, Copy)]
struct RegisteredRegion {
    addr: usize,
    len: usize,
    rkey: u64,
    #[expect(
        dead_code,
        reason = "retained for RDMA domain diagnostics and future GPU transports"
    )]
    domain: MemoryDomain,
}

fn derive_rkey(region_id: u64, addr: usize, len: usize) -> u64 {
    // Deterministic SplitMix64 mix so rkey validates both region identity and address range.
    let mut x = region_id
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(addr as u64)
        .wrapping_add((len as u64).rotate_left(17));
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

fn validate_range(offset: usize, len: usize, total: usize, label: &str) -> Result<()> {
    let end = offset
        .checked_add(len)
        .with_context(|| format!("{label} offset {offset} + len {len} overflows usize"))?;
    ensure!(
        end <= total,
        "{label} range [{offset}..{end}) exceeds registered region len {total}"
    );
    Ok(())
}

/// In-process registered-region KV transport validating bounds, alignment, and `rkey`.
///
/// Ideal for unit-testing disaggregated prefill/decode pipelines without external NICs.
#[derive(Debug)]
pub struct LoopbackKvTransport {
    min_alignment: usize,
    next_region_id: u64,
    next_transfer_id: u64,
    regions: HashMap<RegionId, RegisteredRegion>,
    transfers: HashMap<TransferId, TransferStatus>,
}

impl Default for LoopbackKvTransport {
    fn default() -> Self {
        Self::new()
    }
}

impl LoopbackKvTransport {
    /// Creates a loopback KV transport with [`DEFAULT_KV_ALIGNMENT`] (4-byte) offset validation.
    #[must_use]
    pub fn new() -> Self {
        Self {
            min_alignment: DEFAULT_KV_ALIGNMENT,
            next_region_id: 1,
            next_transfer_id: 1,
            regions: HashMap::new(),
            transfers: HashMap::new(),
        }
    }

    /// Creates a loopback KV transport enforcing a custom power-of-two byte alignment on
    /// transfer offsets and base pointers.
    pub fn with_alignment(min_alignment: usize) -> Result<Self> {
        ensure!(
            min_alignment > 0 && min_alignment.is_power_of_two(),
            "KV transfer alignment must be a non-zero power of two, got {min_alignment}"
        );
        Ok(Self {
            min_alignment,
            ..Self::new()
        })
    }
}

impl KvTransport for LoopbackKvTransport {
    fn kind(&self) -> KvTransportKind {
        KvTransportKind::Loopback
    }

    fn register_region(
        &mut self,
        ptr: *mut u8,
        len: usize,
        domain: MemoryDomain,
    ) -> Result<RemoteKey> {
        ensure!(
            len == 0 || !ptr.is_null(),
            "cannot register null pointer with non-zero length {len}"
        );
        let addr = ptr as usize;
        ensure!(
            len == 0 || addr.is_multiple_of(self.min_alignment),
            "registered base pointer {addr:#x} is not aligned to {} bytes",
            self.min_alignment
        );
        let id = RegionId(self.next_region_id);
        self.next_region_id += 1;
        let rkey = derive_rkey(id.0, addr, len);
        self.regions.insert(
            id,
            RegisteredRegion {
                addr,
                len,
                rkey,
                domain,
            },
        );
        Ok(RemoteKey {
            region_id: id,
            addr: addr as u64,
            len,
            rkey,
        })
    }

    fn unregister_region(&mut self, region_id: RegionId) -> Result<()> {
        self.regions
            .remove(&region_id)
            .with_context(|| format!("unknown region id {}", region_id.0))?;
        Ok(())
    }

    fn write_kv_pages(
        &mut self,
        local_region: RegionId,
        local_offset: usize,
        remote: RemoteKey,
        remote_offset: usize,
        len: usize,
    ) -> Result<TransferId> {
        let local = *self
            .regions
            .get(&local_region)
            .with_context(|| format!("unknown local region {}", local_region.0))?;
        let dst = *self
            .regions
            .get(&remote.region_id)
            .with_context(|| format!("unknown remote region {}", remote.region_id.0))?;

        ensure!(
            dst.rkey == remote.rkey,
            "rkey mismatch for remote region {}: expected {:#x}, got {:#x}",
            remote.region_id.0,
            dst.rkey,
            remote.rkey
        );
        ensure!(
            dst.addr as u64 == remote.addr && dst.len == remote.len,
            "remote key metadata mismatch for region {}",
            remote.region_id.0
        );
        ensure!(
            local_offset.is_multiple_of(self.min_alignment)
                && remote_offset.is_multiple_of(self.min_alignment),
            "transfer offsets ({local_offset}, {remote_offset}) must be aligned to {} bytes",
            self.min_alignment
        );

        validate_range(local_offset, len, local.len, "local")?;
        validate_range(remote_offset, len, dst.len, "remote")?;

        if len > 0 {
            let src_ptr = (local.addr as *const u8).wrapping_add(local_offset);
            let dst_ptr = (dst.addr as *mut u8).wrapping_add(remote_offset);
            // SAFETY: Both `local` and `dst` are caller-registered live memory regions, and
            // `[local_offset..local_offset+len)` and `[remote_offset..remote_offset+len)` were
            // bounds-checked above. `ptr::copy` safely handles overlapping regions.
            unsafe {
                std::ptr::copy(src_ptr, dst_ptr, len);
            }
        }

        let tid = TransferId(self.next_transfer_id);
        self.next_transfer_id += 1;
        self.transfers.insert(tid, TransferStatus::Completed);
        Ok(tid)
    }

    fn poll(&mut self, id: TransferId) -> Result<TransferStatus> {
        self.transfers
            .get(&id)
            .cloned()
            .with_context(|| format!("unknown transfer id {}", id.0))
    }
}

const TCP_KV_MAGIC: [u8; 4] = *b"SKV1";
const TCP_KV_HEADER_BYTES: usize = 4 + 8 * 4;

fn handle_tcp_kv_connection(
    mut stream: TcpStream,
    regions: &Arc<Mutex<HashMap<RegionId, RegisteredRegion>>>,
) {
    let _ = stream.set_nodelay(true);
    let mut header = [0u8; TCP_KV_HEADER_BYTES];
    loop {
        if stream.read_exact(&mut header).is_err() {
            break;
        }
        if header[0..4] != TCP_KV_MAGIC {
            let _ = write_tcp_ack(&mut stream, false, "invalid KV frame magic");
            break;
        }
        let region_id = RegionId(u64::from_le_bytes(header[4..12].try_into().unwrap()));
        let rkey = u64::from_le_bytes(header[12..20].try_into().unwrap());
        let remote_offset = usize::try_from(u64::from_le_bytes(header[20..28].try_into().unwrap()))
            .unwrap_or(usize::MAX);
        let payload_len = usize::try_from(u64::from_le_bytes(header[28..36].try_into().unwrap()))
            .unwrap_or(usize::MAX);

        let mut payload = vec![0u8; payload_len];
        if stream.read_exact(&mut payload).is_err() {
            let _ = write_tcp_ack(&mut stream, false, "truncated KV frame payload");
            break;
        }

        let write_result = (|| -> Result<()> {
            let guard = regions
                .lock()
                .map_err(|_| anyhow::anyhow!("TCP KV region table poisoned"))?;
            let dst = *guard
                .get(&region_id)
                .with_context(|| format!("unknown remote region {}", region_id.0))?;
            ensure!(
                dst.rkey == rkey,
                "rkey mismatch for remote region {}",
                region_id.0
            );
            validate_range(remote_offset, payload_len, dst.len, "remote")?;
            if payload_len > 0 {
                let dst_ptr = (dst.addr as *mut u8).wrapping_add(remote_offset);
                // SAFETY: `dst` is registered in `regions` for the lifetime of the buffer and
                // `[remote_offset..remote_offset+payload_len)` was bounds-checked above.
                unsafe {
                    std::ptr::copy_nonoverlapping(payload.as_ptr(), dst_ptr, payload_len);
                }
            }
            Ok(())
        })();

        match write_result {
            Ok(()) => {
                if write_tcp_ack(&mut stream, true, "").is_err() {
                    break;
                }
            }
            Err(err) => {
                if write_tcp_ack(&mut stream, false, &err.to_string()).is_err() {
                    break;
                }
            }
        }
    }
}

fn write_tcp_ack(stream: &mut TcpStream, ok: bool, msg: &str) -> Result<()> {
    let status = u8::from(!ok);
    let bytes = msg.as_bytes();
    let len = u32::try_from(bytes.len()).unwrap_or(u32::MAX);
    stream.write_all(&[status])?;
    stream.write_all(&len.to_le_bytes())?;
    if !bytes.is_empty() {
        stream.write_all(bytes)?;
    }
    stream.flush()?;
    Ok(())
}

fn read_tcp_ack(stream: &mut TcpStream) -> Result<TransferStatus> {
    let mut status = [0u8; 1];
    stream.read_exact(&mut status)?;
    let mut len_buf = [0u8; 4];
    stream.read_exact(&mut len_buf)?;
    let msg_len = u32::from_le_bytes(len_buf) as usize;
    let mut msg_bytes = vec![0u8; msg_len];
    if msg_len > 0 {
        stream.read_exact(&mut msg_bytes)?;
    }
    if status[0] == 0 {
        Ok(TransferStatus::Completed)
    } else {
        Ok(TransferStatus::Failed(
            String::from_utf8_lossy(&msg_bytes).into_owned(),
        ))
    }
}

/// Real TCP socket KV-page transport using length-prefixed framed writes with `TCP_NODELAY`.
///
/// Supports both receiver-side listening (`TcpKvTransport::bind`) and sender-side writing
/// (`TcpKvTransport::connect`) over IPv4/IPv6 sockets when InfiniBand/RoCE NICs are absent.
pub struct TcpKvTransport {
    local_addr: Option<SocketAddr>,
    peer_stream: Option<TcpStream>,
    regions: Arc<Mutex<HashMap<RegionId, RegisteredRegion>>>,
    next_region_id: u64,
    next_transfer_id: u64,
    transfers: HashMap<TransferId, TransferStatus>,
    shutdown: Arc<AtomicBool>,
    listener_thread: Option<JoinHandle<()>>,
}

impl TcpKvTransport {
    /// Starts a TCP KV receiver listening on `bind_addr` (e.g. `"127.0.0.1:0"`).
    ///
    /// Incoming framed KV writes are validated against regions registered on this transport
    /// and copied directly into the destination buffer.
    pub fn bind(bind_addr: &str) -> Result<Self> {
        let listener = TcpListener::bind(bind_addr)
            .with_context(|| format!("failed to bind TcpKvTransport on {bind_addr}"))?;
        let local_addr = listener.local_addr()?;
        let regions = Arc::new(Mutex::new(HashMap::new()));
        let shutdown = Arc::new(AtomicBool::new(false));

        let regions_bg = Arc::clone(&regions);
        let shutdown_bg = Arc::clone(&shutdown);
        let listener_thread = thread::Builder::new()
            .name("siphon-tcp-kv-listener".to_owned())
            .spawn(move || {
                for incoming in listener.incoming() {
                    if shutdown_bg.load(Ordering::Acquire) {
                        break;
                    }
                    if let Ok(stream) = incoming {
                        let reg = Arc::clone(&regions_bg);
                        thread::spawn(move || handle_tcp_kv_connection(stream, &reg));
                    }
                }
            })
            .context("failed to spawn TcpKvTransport listener thread")?;

        Ok(Self {
            local_addr: Some(local_addr),
            peer_stream: None,
            regions,
            next_region_id: 1,
            next_transfer_id: 1,
            transfers: HashMap::new(),
            shutdown,
            listener_thread: Some(listener_thread),
        })
    }

    /// Connects a TCP KV sender to a remote [`TcpKvTransport::bind`] listener at `peer_addr`.
    pub fn connect(peer_addr: SocketAddr) -> Result<Self> {
        let mut last_err = None;
        let mut stream = None;
        for _ in 0..20 {
            match TcpStream::connect(peer_addr) {
                Ok(s) => {
                    stream = Some(s);
                    break;
                }
                Err(err) => {
                    last_err = Some(err);
                    thread::sleep(Duration::from_millis(5));
                }
            }
        }
        let stream = stream.ok_or_else(|| {
            anyhow::anyhow!(
                "failed to connect TcpKvTransport to {peer_addr}: {}",
                last_err.map_or_else(|| "unknown error".to_owned(), |e| e.to_string())
            )
        })?;
        stream.set_nodelay(true)?;

        Ok(Self {
            local_addr: None,
            peer_stream: Some(stream),
            regions: Arc::new(Mutex::new(HashMap::new())),
            next_region_id: 1,
            next_transfer_id: 1,
            transfers: HashMap::new(),
            shutdown: Arc::new(AtomicBool::new(false)),
            listener_thread: None,
        })
    }

    /// Returns the local listening [`SocketAddr`] if created via [`Self::bind`].
    #[must_use]
    pub const fn local_addr(&self) -> Option<SocketAddr> {
        self.local_addr
    }
}

impl Drop for TcpKvTransport {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Release);
        if let Some(addr) = self.local_addr {
            // Wake the blocking accept loop so the listener thread exits cleanly.
            let _ = TcpStream::connect(addr);
        }
        if let Some(handle) = self.listener_thread.take() {
            let _ = handle.join();
        }
    }
}

impl KvTransport for TcpKvTransport {
    fn kind(&self) -> KvTransportKind {
        KvTransportKind::Tcp
    }

    fn register_region(
        &mut self,
        ptr: *mut u8,
        len: usize,
        domain: MemoryDomain,
    ) -> Result<RemoteKey> {
        ensure!(
            len == 0 || !ptr.is_null(),
            "cannot register null pointer with non-zero length {len}"
        );
        let id = RegionId(self.next_region_id);
        self.next_region_id += 1;
        let addr = ptr as usize;
        let rkey = derive_rkey(id.0, addr, len);
        let mut guard = self
            .regions
            .lock()
            .map_err(|_| anyhow::anyhow!("TCP KV region table poisoned"))?;
        guard.insert(
            id,
            RegisteredRegion {
                addr,
                len,
                rkey,
                domain,
            },
        );
        Ok(RemoteKey {
            region_id: id,
            addr: addr as u64,
            len,
            rkey,
        })
    }

    fn unregister_region(&mut self, region_id: RegionId) -> Result<()> {
        let mut guard = self
            .regions
            .lock()
            .map_err(|_| anyhow::anyhow!("TCP KV region table poisoned"))?;
        guard
            .remove(&region_id)
            .with_context(|| format!("unknown region id {}", region_id.0))?;
        Ok(())
    }

    fn write_kv_pages(
        &mut self,
        local_region: RegionId,
        local_offset: usize,
        remote: RemoteKey,
        remote_offset: usize,
        len: usize,
    ) -> Result<TransferId> {
        let local = {
            let guard = self
                .regions
                .lock()
                .map_err(|_| anyhow::anyhow!("TCP KV region table poisoned"))?;
            *guard
                .get(&local_region)
                .with_context(|| format!("unknown local region {}", local_region.0))?
        };
        validate_range(local_offset, len, local.len, "local")?;
        validate_range(remote_offset, len, remote.len, "remote")?;

        let stream = self.peer_stream.as_mut().context(
            "TcpKvTransport is not connected to a remote peer (use TcpKvTransport::connect)",
        )?;

        let mut header = [0u8; TCP_KV_HEADER_BYTES];
        header[0..4].copy_from_slice(&TCP_KV_MAGIC);
        header[4..12].copy_from_slice(&remote.region_id.0.to_le_bytes());
        header[12..20].copy_from_slice(&remote.rkey.to_le_bytes());
        header[20..28].copy_from_slice(&(remote_offset as u64).to_le_bytes());
        header[28..36].copy_from_slice(&(len as u64).to_le_bytes());
        stream.write_all(&header)?;

        if len > 0 {
            let src_ptr = (local.addr as *const u8).wrapping_add(local_offset);
            // SAFETY: `local` is a caller-registered live buffer and `[local_offset..local_offset+len)`
            // was bounds-checked above.
            let slice = unsafe { std::slice::from_raw_parts(src_ptr, len) };
            stream.write_all(slice)?;
        }
        stream.flush()?;

        let status = read_tcp_ack(stream)?;
        let tid = TransferId(self.next_transfer_id);
        self.next_transfer_id += 1;
        self.transfers.insert(tid, status);
        Ok(tid)
    }

    fn poll(&mut self, id: TransferId) -> Result<TransferStatus> {
        self.transfers
            .get(&id)
            .cloned()
            .with_context(|| format!("unknown transfer id {}", id.0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loopback_kv_transport_copies_and_validates_bounds_and_alignment() {
        let mut xport = LoopbackKvTransport::with_alignment(16).unwrap();
        assert_eq!(xport.kind(), KvTransportKind::Loopback);

        // Allocate 16-byte aligned u128-backed buffers.
        let mut src_aligned = vec![0u128; 16];
        let mut dst_aligned = vec![0u128; 16];
        let src_bytes =
            unsafe { std::slice::from_raw_parts_mut(src_aligned.as_mut_ptr().cast::<u8>(), 256) };
        let dst_bytes =
            unsafe { std::slice::from_raw_parts_mut(dst_aligned.as_mut_ptr().cast::<u8>(), 256) };
        for (i, b) in src_bytes.iter_mut().enumerate() {
            *b = u8::try_from(i & 0xFF).unwrap();
        }

        let src_key = xport
            .register_region(
                src_bytes.as_mut_ptr(),
                src_bytes.len(),
                MemoryDomain::HostPinned,
            )
            .unwrap();
        let dst_key = xport
            .register_region(
                dst_bytes.as_mut_ptr(),
                dst_bytes.len(),
                MemoryDomain::MetalShared,
            )
            .unwrap();

        // Misaligned offset must fail.
        assert!(
            xport
                .write_kv_pages(src_key.region_id, 4, dst_key, 0, 32)
                .is_err()
        );
        // Out-of-bounds must fail.
        assert!(
            xport
                .write_kv_pages(src_key.region_id, 0, dst_key, 240, 32)
                .is_err()
        );
        // Bad rkey must fail.
        let mut bad_key = dst_key;
        bad_key.rkey ^= 1;
        assert!(
            xport
                .write_kv_pages(src_key.region_id, 0, bad_key, 0, 32)
                .is_err()
        );

        let tid = xport
            .write_kv_pages(src_key.region_id, 16, dst_key, 32, 64)
            .unwrap();
        assert_eq!(xport.poll(tid).unwrap(), TransferStatus::Completed);
        assert_eq!(&dst_bytes[32..96], &src_bytes[16..80]);

        xport.unregister_region(src_key.region_id).unwrap();
        xport.unregister_region(dst_key.region_id).unwrap();
    }

    #[test]
    fn tcp_kv_transport_transfers_pages_over_real_sockets() {
        let mut server = TcpKvTransport::bind("127.0.0.1:0").unwrap();
        let addr = server.local_addr().unwrap();
        let mut client = TcpKvTransport::connect(addr).unwrap();
        assert_eq!(client.kind(), KvTransportKind::Tcp);

        let mut src_kv: Vec<u8> = (0..4096usize)
            .map(|i| u8::try_from((i * 37 + 11) & 0xFF).unwrap())
            .collect();
        let mut dst_kv = vec![0u8; 4096];

        let remote_key = server
            .register_region(dst_kv.as_mut_ptr(), dst_kv.len(), MemoryDomain::HostPinned)
            .unwrap();
        let local_key = client
            .register_region(src_kv.as_mut_ptr(), src_kv.len(), MemoryDomain::HostPinned)
            .unwrap();

        let tid1 = client
            .write_kv_pages(local_key.region_id, 0, remote_key, 0, 2048)
            .unwrap();
        assert_eq!(client.poll(tid1).unwrap(), TransferStatus::Completed);

        let tid2 = client
            .write_kv_pages(local_key.region_id, 2048, remote_key, 2048, 2048)
            .unwrap();
        assert_eq!(client.poll(tid2).unwrap(), TransferStatus::Completed);

        assert_eq!(dst_kv, src_kv);

        // Verify remote rkey rejection propagates cleanly as TransferStatus::Failed.
        let mut bad_remote = remote_key;
        bad_remote.rkey ^= 0xDEAD;
        let tid_bad = client
            .write_kv_pages(local_key.region_id, 0, bad_remote, 0, 64)
            .unwrap();
        assert!(matches!(
            client.poll(tid_bad).unwrap(),
            TransferStatus::Failed(_)
        ));

        client.unregister_region(local_key.region_id).unwrap();
        server.unregister_region(remote_key.region_id).unwrap();
    }
}
