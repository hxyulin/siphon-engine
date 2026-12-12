//! Tensor-parallel and expert-parallel collective communications ([`CollectiveComm`]).
//!
//! Provides two concrete portable implementations runnable on any Linux or macOS host:
//! - [`InProcessCollectiveGroup`]: multi-threaded shared-memory rendezvous for fast unit/parity testing.
//! - [`TcpCollectiveComm`]: real multi-rank TCP socket collectives (`TCP_NODELAY`) for multi-host
//!   or multi-process execution without NCCL/oneCCL.

use std::{
    io::{Read as _, Write as _},
    net::{SocketAddr, TcpListener, TcpStream},
    sync::{Arc, Barrier, Mutex},
    thread,
    time::Duration,
};

use anyhow::{Context as _, Result, bail, ensure};
use serde::{Deserialize, Serialize};

use crate::probe::CollectiveKind;

/// Element-wise reduction operation for [`CollectiveComm::all_reduce_f32`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ReduceOp {
    /// Element-wise sum across all ranks.
    Sum,
    /// Element-wise maximum across all ranks.
    Max,
    /// Element-wise minimum across all ranks.
    Min,
}

impl ReduceOp {
    #[inline]
    fn apply(self, acc: f32, val: f32) -> f32 {
        match self {
            Self::Sum => acc + val,
            Self::Max => acc.max(val),
            Self::Min => acc.min(val),
        }
    }
}

/// Multi-rank collective communication contract for Tensor Parallelism and MoE Expert Parallelism.
pub trait CollectiveComm: Send + Sync {
    /// Underlying collective backend kind.
    fn kind(&self) -> CollectiveKind;

    /// Zero-based rank of this participant in `0..world_size()`.
    fn rank(&self) -> usize;

    /// Total number of ranks in the communicator group.
    fn world_size(&self) -> usize;

    /// In-place element-wise reduction across all ranks, writing identical results to every rank.
    fn all_reduce_f32(&self, data: &mut [f32], op: ReduceOp) -> Result<()>;

    /// Gathers `send` from each rank in rank order into `recv` (`recv.len() == send.len() * world_size()`).
    fn all_gather_f32(&self, send: &[f32], recv: &mut [f32]) -> Result<()>;

    /// Personalized variable-length byte exchange for MoE Expert Parallelism dispatch/combine.
    ///
    /// Rank `i` sends `send_chunks[j]` to rank `j` and receives `recv_chunks[k]` from rank `k`.
    fn all_to_all_bytes(&self, send_chunks: &[&[u8]], recv_chunks: &mut [Vec<u8>]) -> Result<()>;

    /// Synchronizes all ranks in the communicator group.
    fn barrier(&self) -> Result<()>;
}

struct InProcessShared {
    world_size: usize,
    barrier: Barrier,
    f32_slots: Mutex<Vec<Vec<f32>>>,
    byte_slots: Mutex<Vec<Vec<Vec<u8>>>>,
}

/// Factory and handle for an in-process multi-threaded collective communicator group.
#[derive(Clone)]
pub struct InProcessCollectiveGroup {
    rank: usize,
    shared: Arc<InProcessShared>,
}

impl InProcessCollectiveGroup {
    /// Creates `world_size` rank handles sharing a synchronized rendezvous group.
    pub fn spawn(world_size: usize) -> Result<Vec<Self>> {
        ensure!(world_size >= 1, "collective world_size must be >= 1");
        let shared = Arc::new(InProcessShared {
            world_size,
            barrier: Barrier::new(world_size),
            f32_slots: Mutex::new(vec![Vec::new(); world_size]),
            byte_slots: Mutex::new(vec![Vec::new(); world_size]),
        });
        Ok((0..world_size)
            .map(|rank| Self {
                rank,
                shared: Arc::clone(&shared),
            })
            .collect())
    }
}

impl CollectiveComm for InProcessCollectiveGroup {
    fn kind(&self) -> CollectiveKind {
        CollectiveKind::InProcess
    }

    fn rank(&self) -> usize {
        self.rank
    }

    fn world_size(&self) -> usize {
        self.shared.world_size
    }

    fn all_reduce_f32(&self, data: &mut [f32], op: ReduceOp) -> Result<()> {
        if self.shared.world_size == 1 {
            return Ok(());
        }
        {
            let mut slots = self
                .shared
                .f32_slots
                .lock()
                .map_err(|_| anyhow::anyhow!("in-process f32_slots mutex poisoned"))?;
            slots[self.rank].clear();
            slots[self.rank].extend_from_slice(data);
        }
        self.shared.barrier.wait();

        let result = {
            let slots = self
                .shared
                .f32_slots
                .lock()
                .map_err(|_| anyhow::anyhow!("in-process f32_slots mutex poisoned"))?;
            let mut err = None;
            for (r, slot) in slots.iter().enumerate() {
                if slot.len() != data.len() {
                    err = Some(anyhow::anyhow!(
                        "all_reduce_f32 length mismatch: rank {} sent {}, rank {} expected {}",
                        r,
                        slot.len(),
                        self.rank,
                        data.len()
                    ));
                    break;
                }
            }
            if let Some(e) = err {
                Err(e)
            } else {
                data.copy_from_slice(&slots[0]);
                for slot in &slots[1..] {
                    for (acc, &val) in data.iter_mut().zip(slot.iter()) {
                        *acc = op.apply(*acc, val);
                    }
                }
                Ok(())
            }
        };

        self.shared.barrier.wait();
        result
    }

    fn all_gather_f32(&self, send: &[f32], recv: &mut [f32]) -> Result<()> {
        let chunk = send.len();
        ensure!(
            recv.len() == chunk * self.shared.world_size,
            "all_gather_f32 recv len {} != send len {} * world_size {}",
            recv.len(),
            chunk,
            self.shared.world_size
        );
        if self.shared.world_size == 1 {
            recv.copy_from_slice(send);
            return Ok(());
        }
        {
            let mut slots = self
                .shared
                .f32_slots
                .lock()
                .map_err(|_| anyhow::anyhow!("in-process f32_slots mutex poisoned"))?;
            slots[self.rank].clear();
            slots[self.rank].extend_from_slice(send);
        }
        self.shared.barrier.wait();

        let result = {
            let slots = self
                .shared
                .f32_slots
                .lock()
                .map_err(|_| anyhow::anyhow!("in-process f32_slots mutex poisoned"))?;
            let mut err = None;
            for (r, slot) in slots.iter().enumerate() {
                if slot.len() != chunk {
                    err = Some(anyhow::anyhow!(
                        "all_gather_f32 chunk mismatch: rank {r} sent {}, expected {chunk}",
                        slot.len()
                    ));
                    break;
                }
                recv[r * chunk..(r + 1) * chunk].copy_from_slice(slot);
            }
            err.map_or(Ok(()), Err)
        };

        self.shared.barrier.wait();
        result
    }

    fn all_to_all_bytes(&self, send_chunks: &[&[u8]], recv_chunks: &mut [Vec<u8>]) -> Result<()> {
        ensure!(
            send_chunks.len() == self.shared.world_size
                && recv_chunks.len() == self.shared.world_size,
            "all_to_all_bytes chunk counts ({}, {}) must equal world_size {}",
            send_chunks.len(),
            recv_chunks.len(),
            self.shared.world_size
        );
        if self.shared.world_size == 1 {
            recv_chunks[0].clear();
            recv_chunks[0].extend_from_slice(send_chunks[0]);
            return Ok(());
        }
        {
            let mut slots = self
                .shared
                .byte_slots
                .lock()
                .map_err(|_| anyhow::anyhow!("in-process byte_slots mutex poisoned"))?;
            slots[self.rank] = send_chunks.iter().map(|c| c.to_vec()).collect();
        }
        self.shared.barrier.wait();

        {
            let slots = self
                .shared
                .byte_slots
                .lock()
                .map_err(|_| anyhow::anyhow!("in-process byte_slots mutex poisoned"))?;
            for (src, dst_slot) in recv_chunks.iter_mut().enumerate() {
                dst_slot.clear();
                dst_slot.extend_from_slice(&slots[src][self.rank]);
            }
        }

        self.shared.barrier.wait();
        Ok(())
    }

    fn barrier(&self) -> Result<()> {
        if self.shared.world_size > 1 {
            self.shared.barrier.wait();
        }
        Ok(())
    }
}

const OP_BARRIER: u8 = 0x01;
const OP_ALL_REDUCE_F32: u8 = 0x02;
const OP_ALL_GATHER_F32: u8 = 0x03;
const OP_ALL_TO_ALL_BYTES: u8 = 0x04;

enum TcpRole {
    Coordinator { peers: Mutex<Vec<TcpStream>> },
    Worker { coord: Mutex<TcpStream> },
}

/// Bound TCP coordinator listener for rank 0 before all worker ranks connect.
pub struct TcpCollectiveListener {
    listener: TcpListener,
    local_addr: SocketAddr,
    world_size: usize,
}

impl TcpCollectiveListener {
    /// Binds a coordinator listener on `bind_addr` (e.g. `"127.0.0.1:0"`) for `world_size` ranks.
    pub fn bind(bind_addr: &str, world_size: usize) -> Result<Self> {
        ensure!(world_size >= 1, "world_size must be >= 1");
        let listener = TcpListener::bind(bind_addr)
            .with_context(|| format!("failed to bind TcpCollectiveListener on {bind_addr}"))?;
        let local_addr = listener.local_addr()?;
        Ok(Self {
            listener,
            local_addr,
            world_size,
        })
    }

    /// Returns the bound listening address to share with ranks `1..world_size`.
    #[must_use]
    pub const fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    /// Accepts connections from ranks `1..world_size` and returns rank 0's [`TcpCollectiveComm`].
    pub fn accept_all(self) -> Result<TcpCollectiveComm> {
        let mut peers: Vec<Option<TcpStream>> = (1..self.world_size).map(|_| None).collect();
        let mut accepted = 0usize;
        while accepted + 1 < self.world_size {
            let (mut stream, _) = self.listener.accept()?;
            stream.set_nodelay(true)?;
            let mut rank_buf = [0u8; 4];
            stream.read_exact(&mut rank_buf)?;
            let peer_rank = u32::from_le_bytes(rank_buf) as usize;
            ensure!(
                peer_rank >= 1 && peer_rank < self.world_size,
                "invalid peer rank {peer_rank} for world_size {}",
                self.world_size
            );
            ensure!(
                peers[peer_rank - 1].is_none(),
                "duplicate connection for rank {peer_rank}"
            );
            peers[peer_rank - 1] = Some(stream);
            accepted += 1;
        }
        let ordered = peers
            .into_iter()
            .map(|p| p.expect("all peer slots populated"))
            .collect();
        Ok(TcpCollectiveComm {
            rank: 0,
            world_size: self.world_size,
            role: TcpRole::Coordinator {
                peers: Mutex::new(ordered),
            },
        })
    }
}

/// Real multi-rank TCP socket collective communicator (`TCP_NODELAY`).
pub struct TcpCollectiveComm {
    rank: usize,
    world_size: usize,
    role: TcpRole,
}

impl TcpCollectiveComm {
    /// Connects a worker rank (`1..world_size`) to rank 0's [`TcpCollectiveListener`].
    pub fn connect(coord_addr: SocketAddr, rank: usize, world_size: usize) -> Result<Self> {
        ensure!(world_size >= 1, "world_size must be >= 1");
        ensure!(
            rank >= 1 && rank < world_size,
            "worker rank {rank} must be in 1..{world_size}"
        );
        let mut last_err = None;
        let mut stream = None;
        for _ in 0..40 {
            match TcpStream::connect(coord_addr) {
                Ok(s) => {
                    stream = Some(s);
                    break;
                }
                Err(e) => {
                    last_err = Some(e);
                    thread::sleep(Duration::from_millis(5));
                }
            }
        }
        let mut stream = stream.ok_or_else(|| {
            anyhow::anyhow!(
                "rank {rank} failed to connect to coordinator {coord_addr}: {}",
                last_err.map_or_else(|| "unknown error".to_owned(), |e| e.to_string())
            )
        })?;
        stream.set_nodelay(true)?;
        let rank_u32 = u32::try_from(rank).context("rank overflows u32")?;
        stream.write_all(&rank_u32.to_le_bytes())?;
        stream.flush()?;
        Ok(Self {
            rank,
            world_size,
            role: TcpRole::Worker {
                coord: Mutex::new(stream),
            },
        })
    }

    /// Spawns a complete `world_size`-rank TCP communicator group bound to `127.0.0.1:0`
    /// over real loopback TCP sockets.
    pub fn spawn_local_group(world_size: usize) -> Result<Vec<Self>> {
        let listener = TcpCollectiveListener::bind("127.0.0.1:0", world_size)?;
        let addr = listener.local_addr();

        let worker_handles: Vec<_> = (1..world_size)
            .map(|r| thread::spawn(move || Self::connect(addr, r, world_size)))
            .collect();

        let rank0 = listener.accept_all()?;
        let mut comms = Vec::with_capacity(world_size);
        comms.push(rank0);
        for h in worker_handles {
            let comm = h
                .join()
                .map_err(|_| anyhow::anyhow!("TCP collective worker init thread panicked"))??;
            comms.push(comm);
        }
        Ok(comms)
    }
}

fn write_u64(stream: &mut TcpStream, v: u64) -> Result<()> {
    stream.write_all(&v.to_le_bytes())?;
    Ok(())
}

fn read_u64(stream: &mut TcpStream) -> Result<u64> {
    let mut buf = [0u8; 8];
    stream.read_exact(&mut buf)?;
    Ok(u64::from_le_bytes(buf))
}

fn write_f32_slice(stream: &mut TcpStream, data: &[f32]) -> Result<()> {
    write_u64(stream, data.len() as u64)?;
    let mut bytes = Vec::with_capacity(data.len() * 4);
    for &v in data {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    stream.write_all(&bytes)?;
    stream.flush()?;
    Ok(())
}

fn read_f32_vec(stream: &mut TcpStream, expected_len: usize) -> Result<Vec<f32>> {
    let len = usize::try_from(read_u64(stream)?).context("f32 payload len overflow")?;
    ensure!(
        len == expected_len,
        "TCP collective f32 length mismatch: got {len}, expected {expected_len}"
    );
    let mut bytes = vec![0u8; len * 4];
    stream.read_exact(&mut bytes)?;
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect())
}

fn read_op_tag(stream: &mut TcpStream, expected: u8) -> Result<()> {
    let mut tag = [0u8; 1];
    stream.read_exact(&mut tag)?;
    if tag[0] != expected {
        bail!(
            "TCP collective protocol mismatch: expected op tag {expected:#x}, got {:#x}",
            tag[0]
        );
    }
    Ok(())
}

impl CollectiveComm for TcpCollectiveComm {
    fn kind(&self) -> CollectiveKind {
        CollectiveKind::Tcp
    }

    fn rank(&self) -> usize {
        self.rank
    }

    fn world_size(&self) -> usize {
        self.world_size
    }

    fn all_reduce_f32(&self, data: &mut [f32], op: ReduceOp) -> Result<()> {
        if self.world_size == 1 {
            return Ok(());
        }
        match &self.role {
            TcpRole::Coordinator { peers } => {
                let mut guard = peers
                    .lock()
                    .map_err(|_| anyhow::anyhow!("coordinator peers mutex poisoned"))?;
                for peer in guard.iter_mut() {
                    read_op_tag(peer, OP_ALL_REDUCE_F32)?;
                    let remote = read_f32_vec(peer, data.len())?;
                    for (acc, &val) in data.iter_mut().zip(&remote) {
                        *acc = op.apply(*acc, val);
                    }
                }
                for peer in guard.iter_mut() {
                    write_f32_slice(peer, data)?;
                }
                Ok(())
            }
            TcpRole::Worker { coord } => {
                let mut stream = coord
                    .lock()
                    .map_err(|_| anyhow::anyhow!("worker coord mutex poisoned"))?;
                stream.write_all(&[OP_ALL_REDUCE_F32])?;
                write_f32_slice(&mut stream, data)?;
                let reduced = read_f32_vec(&mut stream, data.len())?;
                data.copy_from_slice(&reduced);
                Ok(())
            }
        }
    }

    fn all_gather_f32(&self, send: &[f32], recv: &mut [f32]) -> Result<()> {
        let chunk = send.len();
        ensure!(
            recv.len() == chunk * self.world_size,
            "all_gather_f32 recv len {} != send len {} * world_size {}",
            recv.len(),
            chunk,
            self.world_size
        );
        if self.world_size == 1 {
            recv.copy_from_slice(send);
            return Ok(());
        }
        match &self.role {
            TcpRole::Coordinator { peers } => {
                recv[0..chunk].copy_from_slice(send);
                let mut guard = peers
                    .lock()
                    .map_err(|_| anyhow::anyhow!("coordinator peers mutex poisoned"))?;
                for (idx, peer) in guard.iter_mut().enumerate() {
                    read_op_tag(peer, OP_ALL_GATHER_F32)?;
                    let remote = read_f32_vec(peer, chunk)?;
                    let r = idx + 1;
                    recv[r * chunk..(r + 1) * chunk].copy_from_slice(&remote);
                }
                for peer in guard.iter_mut() {
                    write_f32_slice(peer, recv)?;
                }
                Ok(())
            }
            TcpRole::Worker { coord } => {
                let mut stream = coord
                    .lock()
                    .map_err(|_| anyhow::anyhow!("worker coord mutex poisoned"))?;
                stream.write_all(&[OP_ALL_GATHER_F32])?;
                write_f32_slice(&mut stream, send)?;
                let gathered = read_f32_vec(&mut stream, recv.len())?;
                recv.copy_from_slice(&gathered);
                Ok(())
            }
        }
    }

    fn all_to_all_bytes(&self, send_chunks: &[&[u8]], recv_chunks: &mut [Vec<u8>]) -> Result<()> {
        ensure!(
            send_chunks.len() == self.world_size && recv_chunks.len() == self.world_size,
            "all_to_all_bytes chunk counts ({}, {}) must equal world_size {}",
            send_chunks.len(),
            recv_chunks.len(),
            self.world_size
        );
        if self.world_size == 1 {
            recv_chunks[0].clear();
            recv_chunks[0].extend_from_slice(send_chunks[0]);
            return Ok(());
        }
        match &self.role {
            TcpRole::Coordinator { peers } => {
                let mut matrix: Vec<Vec<Vec<u8>>> = Vec::with_capacity(self.world_size);
                matrix.push(send_chunks.iter().map(|c| c.to_vec()).collect());

                let mut guard = peers
                    .lock()
                    .map_err(|_| anyhow::anyhow!("coordinator peers mutex poisoned"))?;
                for peer in guard.iter_mut() {
                    read_op_tag(peer, OP_ALL_TO_ALL_BYTES)?;
                    let mut row = Vec::with_capacity(self.world_size);
                    for _ in 0..self.world_size {
                        let len = usize::try_from(read_u64(peer)?)
                            .context("all_to_all chunk len overflow")?;
                        let mut buf = vec![0u8; len];
                        if len > 0 {
                            peer.read_exact(&mut buf)?;
                        }
                        row.push(buf);
                    }
                    matrix.push(row);
                }

                for (src, dst_slot) in recv_chunks.iter_mut().enumerate() {
                    dst_slot.clear();
                    dst_slot.extend_from_slice(&matrix[src][0]);
                }

                for (idx, peer) in guard.iter_mut().enumerate() {
                    let dst_rank = idx + 1;
                    for row in &matrix {
                        let chunk = &row[dst_rank];
                        write_u64(peer, chunk.len() as u64)?;
                        if !chunk.is_empty() {
                            peer.write_all(chunk)?;
                        }
                    }
                    peer.flush()?;
                }
                Ok(())
            }
            TcpRole::Worker { coord } => {
                let mut stream = coord
                    .lock()
                    .map_err(|_| anyhow::anyhow!("worker coord mutex poisoned"))?;
                stream.write_all(&[OP_ALL_TO_ALL_BYTES])?;
                for chunk in send_chunks {
                    write_u64(&mut stream, chunk.len() as u64)?;
                    if !chunk.is_empty() {
                        stream.write_all(chunk)?;
                    }
                }
                stream.flush()?;

                for dst_slot in recv_chunks.iter_mut() {
                    let len = usize::try_from(read_u64(&mut stream)?)
                        .context("all_to_all recv len overflow")?;
                    dst_slot.resize(len, 0);
                    if len > 0 {
                        stream.read_exact(dst_slot)?;
                    }
                }
                Ok(())
            }
        }
    }

    fn barrier(&self) -> Result<()> {
        if self.world_size == 1 {
            return Ok(());
        }
        match &self.role {
            TcpRole::Coordinator { peers } => {
                let mut guard = peers
                    .lock()
                    .map_err(|_| anyhow::anyhow!("coordinator peers mutex poisoned"))?;
                for peer in guard.iter_mut() {
                    read_op_tag(peer, OP_BARRIER)?;
                }
                for peer in guard.iter_mut() {
                    peer.write_all(&[OP_BARRIER])?;
                    peer.flush()?;
                }
                Ok(())
            }
            TcpRole::Worker { coord } => {
                let mut stream = coord
                    .lock()
                    .map_err(|_| anyhow::anyhow!("worker coord mutex poisoned"))?;
                stream.write_all(&[OP_BARRIER])?;
                stream.flush()?;
                read_op_tag(&mut stream, OP_BARRIER)?;
                Ok(())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn exercise_collective_suite<C: CollectiveComm + 'static>(comms: Vec<C>) {
        let world_size = comms.len();
        let handles: Vec<_> = comms
            .into_iter()
            .map(|comm| {
                thread::spawn(move || {
                    let r = comm.rank();
                    assert_eq!(comm.world_size(), world_size);

                    // 1. AllReduce Sum
                    let mut sum_buf =
                        vec![(r + 1) as f32, (r + 1) as f32 * 10.0, -((r + 1) as f32)];
                    comm.all_reduce_f32(&mut sum_buf, ReduceOp::Sum).unwrap();
                    let expected_sum = (world_size * (world_size + 1) / 2) as f32;
                    assert_eq!(
                        sum_buf,
                        vec![expected_sum, expected_sum * 10.0, -expected_sum]
                    );

                    // 2. AllReduce Max & Min
                    let mut max_buf = vec![(r + 1) as f32, -((r + 1) as f32)];
                    comm.all_reduce_f32(&mut max_buf, ReduceOp::Max).unwrap();
                    assert_eq!(max_buf, vec![world_size as f32, -1.0]);

                    let mut min_buf = vec![(r + 1) as f32, -((r + 1) as f32)];
                    comm.all_reduce_f32(&mut min_buf, ReduceOp::Min).unwrap();
                    assert_eq!(min_buf, vec![1.0, -(world_size as f32)]);

                    // 3. AllGather
                    let send = vec![(r * 100 + 1) as f32, (r * 100 + 2) as f32];
                    let mut recv = vec![0.0_f32; world_size * 2];
                    comm.all_gather_f32(&send, &mut recv).unwrap();
                    let mut expected_gather = Vec::with_capacity(world_size * 2);
                    for k in 0..world_size {
                        expected_gather.push((k * 100 + 1) as f32);
                        expected_gather.push((k * 100 + 2) as f32);
                    }
                    assert_eq!(recv, expected_gather);

                    // 4. AllToAll bytes (MoE expert dispatch/combine)
                    let payloads: Vec<Vec<u8>> = (0..world_size)
                        .map(|dst| format!("from{r}->to{dst}").into_bytes())
                        .collect();
                    let send_refs: Vec<&[u8]> = payloads.iter().map(Vec::as_slice).collect();
                    let mut recv_chunks = vec![Vec::new(); world_size];
                    comm.all_to_all_bytes(&send_refs, &mut recv_chunks).unwrap();
                    for (src, got) in recv_chunks.iter().enumerate() {
                        assert_eq!(got.as_slice(), format!("from{src}->to{r}").as_bytes());
                    }

                    // 5. Barrier
                    comm.barrier().unwrap();
                })
            })
            .collect();

        for h in handles {
            h.join().unwrap();
        }
    }

    #[test]
    fn in_process_collective_2_and_4_ranks() {
        for world_size in [2, 4] {
            let group = InProcessCollectiveGroup::spawn(world_size).unwrap();
            assert_eq!(group[0].kind(), CollectiveKind::InProcess);
            exercise_collective_suite(group);
        }
    }

    #[test]
    fn tcp_collective_2_and_4_ranks() {
        for world_size in [2, 4] {
            let group = TcpCollectiveComm::spawn_local_group(world_size).unwrap();
            assert_eq!(group[0].kind(), CollectiveKind::Tcp);
            exercise_collective_suite(group);
        }
    }
}
