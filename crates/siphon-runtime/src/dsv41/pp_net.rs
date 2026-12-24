//! Low-latency binary-framed `TCP_NODELAY` pipeline-parallel Stage-0 RPC protocol for
//! DeepSeek-V4.1-Flash across 2-host LAN/RDMA clusters (e.g., 2× DGX Spark).
//!
//! Architecture:
//! - **Stage 0 Worker (Host A, layers `0..cut`, NVMe Engram)**: runs [`Dsv41Stage0Server`] backed
//!   by `Dsv41CudaEngine` (Linux/Windows) or [`Dsv41CpuEngine`] (CPU/macOS).
//! - **Coordinator / Stage 1 (Host B, layers `cut..N`, `lm_head`, `embed`, `DSpark`, `DFly-2`,
//!   `DFlash-2`, `PromptLookup`)**: connects via [`Dsv41Stage0Client`] and runs every speculative
//!   mode 100% locally on Host B.
//!
//! Per speculative verify round (`M` tokens), ONLY `tokens: [u32; M]` (`4 * M` bytes) travels
//! Host B -> Host A, and ONLY `(h: [M, hc_mult, hidden_size], pre_mix: [M, hc_mult])` (`40 KiB/tok`
//! in BF16 or `20 KiB/tok` in FP8) returns Host A -> Host B. Zero `129K` logits, drafter weights,
//! or DFly-2 KV caches ever cross the network.

use std::{
    io::{ErrorKind, Read, Write},
    net::{TcpListener, TcpStream, ToSocketAddrs},
    path::Path,
    sync::Arc,
};

use anyhow::{Context as _, Result, bail, ensure};
use laminar_runtime::cpu_rust::{FP8_E4M3_LUT, bf16_to_f32, f32_to_bf16};

#[cfg(any(target_os = "linux", target_os = "windows"))]
use crate::dsv41::cuda::{Dsv41CudaEngine, Dsv41CudaState};
use crate::{
    decoder_engine::{ActivationWireFormat, transport::f32_to_fp8_e4m3},
    dsv41::cpu::{
        Dsv41CacheSnapshot, Dsv41CaptureOpts, Dsv41CpuEngine, Dsv41StageBoundary, Dsv41State,
    },
};

/// Wire protocol magic header (`"DS41"`).
const DSV41_WIRE_MAGIC: [u8; 4] = *b"DS41";
/// Wire protocol version.
const DSV41_WIRE_VERSION: u8 = 1;
/// Defensive upper bound on a single framed message payload (`512 MiB`).
const MAX_FRAME_BYTES: usize = 512 * 1024 * 1024;
/// Flag bit in `ForwardTokens` / `SpecPrefetch` / `ConsumeOrForward` requesting Stage 0 to
/// record a rollback snapshot.
const FLAG_RECORD_ROLLBACK: u8 = 1 << 0;
/// Public wire opcode tag for asynchronous `PipeSpec` Stage-0 speculative prefetch (`0x07`).
pub const OP_SPEC_PREFETCH: u8 = 0x07;
/// Public wire opcode tag for `PipeSpec` consume-or-forward (`0x08`).
pub const OP_CONSUME_OR_FORWARD: u8 = 0x08;

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Opcode {
    Ping = 0x01,
    ForwardTokens = 0x02,
    Rollback = 0x03,
    Reset = 0x04,
    Shutdown = 0x05,
    ReloadKernels = 0x06,
    SpecPrefetch = OP_SPEC_PREFETCH,
    ConsumeOrForward = OP_CONSUME_OR_FORWARD,
    RespOk = 0x80,
    RespErr = 0xFF,
}

impl Opcode {
    fn from_u8(v: u8) -> Result<Self> {
        match v {
            0x01 => Ok(Self::Ping),
            0x02 => Ok(Self::ForwardTokens),
            0x03 => Ok(Self::Rollback),
            0x04 => Ok(Self::Reset),
            0x05 => Ok(Self::Shutdown),
            0x06 => Ok(Self::ReloadKernels),
            OP_SPEC_PREFETCH => Ok(Self::SpecPrefetch),
            OP_CONSUME_OR_FORWARD => Ok(Self::ConsumeOrForward),
            0x80 => Ok(Self::RespOk),
            0xFF => Ok(Self::RespErr),
            other => bail!("unknown DeepSeek-V4.1 PP wire opcode 0x{other:02X}"),
        }
    }
}

/// Cumulative `PipeSpec` asynchronous Stage-0 prefetch statistics.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PipeSpecStats {
    /// Number of non-blocking `OP_SPEC_PREFETCH` requests submitted.
    pub prefetches_submitted: u64,
    /// Number of `consume_or_forward_tokens` calls served immediately from the Stage-0 mailbox.
    pub hits: u64,
    /// Number of `consume_or_forward_tokens` calls that rolled back / ran Stage-0 forward on miss.
    pub misses: u64,
}

impl PipeSpecStats {
    /// Fraction of `consume_or_forward_tokens` calls that hit the prefetched Stage-0 mailbox.
    #[must_use]
    pub fn hit_rate(&self) -> f64 {
        let total = self.hits + self.misses;
        if total == 0 {
            0.0
        } else {
            (self.hits as f64) / (total as f64)
        }
    }
}

/// Wire encoding format for the mHC residual stream tensor `h: [seq_len, hc_mult, hidden_size]`.
/// (`pre_mix: [seq_len, hc_mult]` is always transmitted as exact little-endian `f32`.)
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum Dsv41WireFormat {
    /// Packed BF16 (`40 KiB/tok` for `hc=4, hidden=5120`; lossless bit-exact for CUDA BF16 stages).
    #[default]
    Bf16 = 0,
    /// Per-row absmax-scaled OCP FP8 E4M3FN (`~20 KiB/tok` for `hc=4, hidden=5120`).
    Fp8E4m3 = 1,
    /// Exact little-endian FP32 (`80 KiB/tok`; lossless bit-exact for FP32 CPU reference stages).
    F32 = 2,
}

impl Dsv41WireFormat {
    fn from_u8(v: u8) -> Result<Self> {
        match v {
            0 => Ok(Self::Bf16),
            1 => Ok(Self::Fp8E4m3),
            2 => Ok(Self::F32),
            other => bail!("invalid Dsv41WireFormat tag {other}"),
        }
    }

    /// Human-readable label for logs and CLI summaries.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Fp8E4m3 => "fp8",
            Self::F32 => "f32",
        }
    }
}

impl From<ActivationWireFormat> for Dsv41WireFormat {
    fn from(fmt: ActivationWireFormat) -> Self {
        match fmt {
            ActivationWireFormat::Bf16 => Self::Bf16,
            ActivationWireFormat::Fp8E4m3 => Self::Fp8E4m3,
        }
    }
}

/// Geometry and stage range reported by a remote [`Dsv41Stage0Server`] in response to `Ping`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dsv41Stage0Info {
    pub stage_start: usize,
    pub stage_end: usize,
    pub num_hidden_layers: usize,
    pub hc_mult: usize,
    pub hidden_size: usize,
    pub seq_len: usize,
}

// ---------------------------------------------------------------------------
// Compact Binary Framing & Boundary Codec
// ---------------------------------------------------------------------------

struct ByteReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    const fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn read_u8(&mut self) -> Result<u8> {
        ensure!(self.pos < self.buf.len(), "unexpected EOF reading u8");
        let v = self.buf[self.pos];
        self.pos += 1;
        Ok(v)
    }

    fn read_u32(&mut self) -> Result<u32> {
        let slice = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
    }

    fn read_f32(&mut self) -> Result<f32> {
        let slice = self.read_bytes(4)?;
        Ok(f32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| anyhow::anyhow!("byte reader length overflow"))?;
        ensure!(
            end <= self.buf.len(),
            "unexpected EOF reading {n} bytes (remaining {})",
            self.buf.len().saturating_sub(self.pos)
        );
        let slice = &self.buf[self.pos..end];
        self.pos = end;
        Ok(slice)
    }
}

fn write_frame<W: Write>(w: &mut W, opcode: Opcode, payload: &[u8]) -> Result<()> {
    ensure!(
        payload.len() <= MAX_FRAME_BYTES,
        "DeepSeek-V4.1 PP frame payload ({} bytes) exceeds limit ({MAX_FRAME_BYTES})",
        payload.len()
    );
    let len_u32 = u32::try_from(payload.len()).context("frame payload fits u32")?;
    let mut hdr = [0u8; 10];
    hdr[0..4].copy_from_slice(&DSV41_WIRE_MAGIC);
    hdr[4] = DSV41_WIRE_VERSION;
    hdr[5] = opcode as u8;
    hdr[6..10].copy_from_slice(&len_u32.to_le_bytes());
    w.write_all(&hdr)?;
    if !payload.is_empty() {
        w.write_all(payload)?;
    }
    w.flush()?;
    Ok(())
}

/// Reads the next framed message; returns `Ok(None)` on clean peer EOF.
fn read_frame_opt<R: Read>(r: &mut R) -> Result<Option<(Opcode, Vec<u8>)>> {
    let mut hdr = [0u8; 10];
    match r.read_exact(&mut hdr) {
        Ok(()) => {}
        Err(e)
            if matches!(
                e.kind(),
                ErrorKind::UnexpectedEof | ErrorKind::ConnectionReset | ErrorKind::BrokenPipe
            ) =>
        {
            return Ok(None);
        }
        Err(e) => return Err(e).context("reading DeepSeek-V4.1 PP frame header"),
    }
    ensure!(
        hdr[0..4] == DSV41_WIRE_MAGIC,
        "invalid DeepSeek-V4.1 PP frame magic {:?}",
        &hdr[0..4]
    );
    ensure!(
        hdr[4] == DSV41_WIRE_VERSION,
        "unsupported DeepSeek-V4.1 PP wire version {} (expected {DSV41_WIRE_VERSION})",
        hdr[4]
    );
    let opcode = Opcode::from_u8(hdr[5])?;
    let payload_len = u32::from_le_bytes([hdr[6], hdr[7], hdr[8], hdr[9]]) as usize;
    ensure!(
        payload_len <= MAX_FRAME_BYTES,
        "DeepSeek-V4.1 PP frame payload ({payload_len} bytes) exceeds limit ({MAX_FRAME_BYTES})"
    );
    let mut payload = vec![0u8; payload_len];
    if payload_len > 0 {
        r.read_exact(&mut payload)
            .context("reading DeepSeek-V4.1 PP frame payload")?;
    }
    Ok(Some((opcode, payload)))
}

/// Encodes a [`Dsv41StageBoundary`] (`h` + exact `f32` `pre_mix`) into compact binary wire bytes.
pub fn encode_boundary_payload(
    boundary: &Dsv41StageBoundary,
    wire_format: Dsv41WireFormat,
) -> Result<Vec<u8>> {
    let rows = boundary.seq_len * boundary.hc_mult;
    let h_elems = rows * boundary.dim;
    ensure!(
        boundary.h.len() == h_elems,
        "boundary.h len ({}) != seq_len * hc_mult * dim ({h_elems})",
        boundary.h.len()
    );
    ensure!(
        boundary.pre_mix.len() == rows,
        "boundary.pre_mix len ({}) != seq_len * hc_mult ({rows})",
        boundary.pre_mix.len()
    );

    let h_bytes = match wire_format {
        Dsv41WireFormat::Bf16 => h_elems * 2,
        Dsv41WireFormat::Fp8E4m3 => rows * 4 + h_elems,
        Dsv41WireFormat::F32 => h_elems * 4,
    };
    let mut out = Vec::with_capacity(13 + rows * 4 + h_bytes);
    out.extend_from_slice(&u32::try_from(boundary.seq_len)?.to_le_bytes());
    out.extend_from_slice(&u32::try_from(boundary.hc_mult)?.to_le_bytes());
    out.extend_from_slice(&u32::try_from(boundary.dim)?.to_le_bytes());
    out.push(wire_format as u8);

    // Exact FP32 `pre_mix: [seq_len, hc_mult]`.
    for &pm in &boundary.pre_mix {
        out.extend_from_slice(&pm.to_le_bytes());
    }

    match wire_format {
        Dsv41WireFormat::Bf16 => {
            for &v in &boundary.h {
                out.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
            }
        }
        Dsv41WireFormat::Fp8E4m3 => {
            let dim = boundary.dim;
            let scales_offset = out.len();
            out.resize(scales_offset + rows * 4 + h_elems, 0);
            let (scales_dst, data_dst) = out[scales_offset..].split_at_mut(rows * 4);
            for r in 0..rows {
                let row = &boundary.h[r * dim..(r + 1) * dim];
                let mut absmax = 0.0_f32;
                for &v in row {
                    let a = v.abs();
                    if a > absmax {
                        absmax = a;
                    }
                }
                let scale = if absmax > 0.0 { absmax / 448.0 } else { 1.0 };
                let inv_scale = 1.0 / scale;
                scales_dst[r * 4..(r + 1) * 4].copy_from_slice(&scale.to_le_bytes());
                let dst_row = &mut data_dst[r * dim..(r + 1) * dim];
                for (dst, &v) in dst_row.iter_mut().zip(row) {
                    *dst = f32_to_fp8_e4m3(v * inv_scale);
                }
            }
        }
        Dsv41WireFormat::F32 => {
            for &v in &boundary.h {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
    }

    Ok(out)
}

/// Decodes a [`Dsv41StageBoundary`] from binary wire bytes produced by [`encode_boundary_payload`].
pub fn decode_boundary_payload(payload: &[u8]) -> Result<Dsv41StageBoundary> {
    let mut r = ByteReader::new(payload);
    let seq_len = r.read_u32()? as usize;
    let hc_mult = r.read_u32()? as usize;
    let dim = r.read_u32()? as usize;
    let wire_format = Dsv41WireFormat::from_u8(r.read_u8()?)?;

    let rows = seq_len
        .checked_mul(hc_mult)
        .ok_or_else(|| anyhow::anyhow!("boundary rows overflow"))?;
    let h_elems = rows
        .checked_mul(dim)
        .ok_or_else(|| anyhow::anyhow!("boundary h_elems overflow"))?;

    let mut pre_mix = Vec::with_capacity(rows);
    for _ in 0..rows {
        pre_mix.push(r.read_f32()?);
    }

    let mut h = Vec::with_capacity(h_elems);
    match wire_format {
        Dsv41WireFormat::Bf16 => {
            let bytes = r.read_bytes(h_elems * 2)?;
            for ch in bytes.as_chunks::<2>().0 {
                h.push(bf16_to_f32(u16::from_le_bytes(*ch)));
            }
        }
        Dsv41WireFormat::Fp8E4m3 => {
            let mut scales = Vec::with_capacity(rows);
            for _ in 0..rows {
                scales.push(r.read_f32()?);
            }
            let fp8_bytes = r.read_bytes(h_elems)?;
            for (row_idx, &scale) in scales.iter().enumerate() {
                let row_fp8 = &fp8_bytes[row_idx * dim..(row_idx + 1) * dim];
                for &b in row_fp8 {
                    h.push(FP8_E4M3_LUT[usize::from(b)] * scale);
                }
            }
        }
        Dsv41WireFormat::F32 => {
            let bytes = r.read_bytes(h_elems * 4)?;
            for ch in bytes.as_chunks::<4>().0 {
                h.push(f32::from_le_bytes(*ch));
            }
        }
    }

    Ok(Dsv41StageBoundary {
        h,
        pre_mix,
        seq_len,
        hc_mult,
        dim,
    })
}

// ---------------------------------------------------------------------------
// Stage 0 Server (Host A: layers 0..cut + NVMe Engram)
// ---------------------------------------------------------------------------

enum Stage0Executor {
    Cpu {
        engine: Arc<Dsv41CpuEngine>,
        state: Box<Dsv41State>,
    },
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    Cuda {
        engine: Arc<Dsv41CudaEngine>,
        state: Box<Dsv41CudaState>,
    },
    #[cfg(test)]
    Simulated(SimulatedStage0),
}

#[cfg(test)]
struct SimulatedStage0 {
    info: Dsv41Stage0Info,
    delay: std::time::Duration,
    kv_tokens: Vec<u32>,
}

#[cfg(test)]
impl SimulatedStage0 {
    const fn new(delay: std::time::Duration, hc_mult: usize, hidden_size: usize) -> Self {
        Self {
            info: Dsv41Stage0Info {
                stage_start: 0,
                stage_end: 20,
                num_hidden_layers: 40,
                hc_mult,
                hidden_size,
                seq_len: 0,
            },
            delay,
            kv_tokens: Vec::new(),
        }
    }

    fn forward_tokens(&mut self, tokens: &[u32], start_pos: usize) -> Result<Dsv41StageBoundary> {
        ensure!(
            start_pos == self.kv_tokens.len(),
            "simulated stage0 start_pos ({start_pos}) != seq_len ({})",
            self.kv_tokens.len()
        );
        if !self.delay.is_zero() {
            std::thread::sleep(self.delay);
        }
        let hc = self.info.hc_mult;
        let dim = self.info.hidden_size;
        let mut h = Vec::with_capacity(tokens.len() * hc * dim);
        let mut pre_mix = Vec::with_capacity(tokens.len() * hc);
        for &tok in tokens {
            self.kv_tokens.push(tok);
            let pos = self.kv_tokens.len();
            // Position- and history-dependent deterministic boundary so any KV mismatch shows up!
            let hist_acc: u64 = self
                .kv_tokens
                .iter()
                .enumerate()
                .fold(0u64, |acc, (i, &t)| {
                    acc.wrapping_add(((i as u64 + 1).wrapping_mul(u64::from(t) + 7)) & 0xFFFF)
                });
            for m in 0..hc {
                pre_mix.push((pos as f32) * 0.25 + (m as f32) * 0.05);
                for d in 0..dim {
                    let v = ((hist_acc % 97) as f32) * 0.01
                        + (tok as f32) * 0.1
                        + (m as f32) * 0.03
                        + (d as f32) * 0.001;
                    h.push(v);
                }
            }
        }
        self.info.seq_len = self.kv_tokens.len();
        Ok(Dsv41StageBoundary {
            h,
            pre_mix,
            seq_len: tokens.len(),
            hc_mult: hc,
            dim,
        })
    }

    fn rollback_to(&mut self, new_len: usize) -> Result<()> {
        ensure!(
            new_len <= self.kv_tokens.len(),
            "simulated rollback {new_len} > seq_len {}",
            self.kv_tokens.len()
        );
        self.kv_tokens.truncate(new_len);
        self.info.seq_len = new_len;
        Ok(())
    }

    fn reset(&mut self) {
        self.kv_tokens.clear();
        self.info.seq_len = 0;
    }
}

impl Stage0Executor {
    fn info(&self) -> Dsv41Stage0Info {
        match self {
            Self::Cpu { engine, state } => {
                let w = engine.weights();
                Dsv41Stage0Info {
                    stage_start: w.stage_start,
                    stage_end: w.stage_end,
                    num_hidden_layers: w.config.num_hidden_layers,
                    hc_mult: w.config.hc_mult,
                    hidden_size: w.config.hidden_size,
                    seq_len: state.seq_len,
                }
            }
            #[cfg(any(target_os = "linux", target_os = "windows"))]
            Self::Cuda { engine, state } => {
                let cfg = engine.config();
                Dsv41Stage0Info {
                    stage_start: engine.stage_start(),
                    stage_end: engine.stage_end(),
                    num_hidden_layers: cfg.num_hidden_layers,
                    hc_mult: cfg.hc_mult,
                    hidden_size: cfg.hidden_size,
                    seq_len: state.seq_len,
                }
            }
            #[cfg(test)]
            Self::Simulated(sim) => sim.info,
        }
    }

    fn take_cpu_snapshot(&mut self) -> Option<Dsv41CacheSnapshot> {
        match self {
            Self::Cpu { state, .. } => state.last_snapshot.take(),
            #[cfg(any(target_os = "linux", target_os = "windows"))]
            Self::Cuda { .. } => None,
            #[cfg(test)]
            Self::Simulated(_) => None,
        }
    }

    fn restore_cpu_snapshot(&mut self, snap: Option<Dsv41CacheSnapshot>) {
        match self {
            Self::Cpu { state, .. } => state.last_snapshot = snap,
            #[cfg(any(target_os = "linux", target_os = "windows"))]
            Self::Cuda { .. } => {}
            #[cfg(test)]
            Self::Simulated(_) => {}
        }
    }

    fn forward_tokens(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        record_rollback: bool,
    ) -> Result<Dsv41StageBoundary> {
        let opts = Dsv41CaptureOpts {
            full_logits: false,
            capture_dspark_hidden: false,
            dflash_tap_layers: Vec::new(),
            capture_dfly2_target_layers: Vec::new(),
            record_rollback_snapshot: record_rollback,
        };
        match self {
            Self::Cpu { engine, state } => {
                let out = engine.forward_stage(state, Some(tokens), None, start_pos, &opts)?;
                Ok(out.boundary)
            }
            #[cfg(any(target_os = "linux", target_os = "windows"))]
            Self::Cuda { engine, state } => {
                let out = engine.forward_stage_cuda(state, Some(tokens), None, start_pos, &opts)?;
                Ok(out.boundary)
            }
            #[cfg(test)]
            Self::Simulated(sim) => sim.forward_tokens(tokens, start_pos),
        }
    }

    fn rollback_to(&mut self, new_len: usize) -> Result<()> {
        match self {
            Self::Cpu { state, .. } => state.rollback_to(new_len),
            #[cfg(any(target_os = "linux", target_os = "windows"))]
            Self::Cuda { state, .. } => state.rollback_to(new_len),
            #[cfg(test)]
            Self::Simulated(sim) => sim.rollback_to(new_len),
        }
    }

    #[cfg_attr(
        not(any(target_os = "linux", target_os = "windows")),
        expect(
            clippy::unnecessary_wraps,
            reason = "CUDA state.reset() returns Result<()> on Linux/Windows"
        )
    )]
    fn reset(&mut self) -> Result<()> {
        match self {
            Self::Cpu { state, .. } => {
                state.reset();
                Ok(())
            }
            #[cfg(any(target_os = "linux", target_os = "windows"))]
            Self::Cuda { state, .. } => state.reset(),
            #[cfg(test)]
            Self::Simulated(sim) => {
                sim.reset();
                Ok(())
            }
        }
    }

    #[cfg_attr(
        not(any(target_os = "linux", target_os = "windows")),
        expect(
            clippy::unnecessary_wraps,
            unused_variables,
            reason = "CUDA reload_kernels returns Result<f64> on Linux/Windows; CPU stage is a no-op"
        )
    )]
    fn reload_kernels(&mut self, jit_dir: Option<&Path>) -> Result<f64> {
        match self {
            Self::Cpu { .. } => Ok(0.0),
            #[cfg(any(target_os = "linux", target_os = "windows"))]
            Self::Cuda { engine, .. } => {
                let t0 = std::time::Instant::now();
                engine.reload_kernels_shared(jit_dir)?;
                Ok(t0.elapsed().as_secs_f64() * 1e3)
            }
            #[cfg(test)]
            Self::Simulated(_) => Ok(0.0),
        }
    }
}

/// 1-slot Stage-0 ready mailbox storing the output of an asynchronous `OP_SPEC_PREFETCH`.
struct SpecPrefetchSlot {
    /// Stage-0 `seq_len` watermark recorded immediately prior to speculative prefetch.
    pre_prefetch_kv_len: usize,
    /// Speculated starting position of the prefetched token batch.
    expected_pos: usize,
    /// Speculated token batch evaluated by Stage 0.
    pred_tokens: Vec<u32>,
    /// Wire format used for `encoded_boundary`.
    wire_format: Dsv41WireFormat,
    /// Raw boundary retained in case the consumer requests a different wire format.
    boundary: Dsv41StageBoundary,
    /// Pre-encoded boundary bytes prepared while Stage 1 was computing layers `cut..N`.
    encoded_boundary: Vec<u8>,
    /// Prior CPU rollback snapshot preserved across speculative prefetch so a double rollback
    /// (rewinding both the prefetch and the preceding verify round) stays 100% bit-exact.
    saved_prev_snapshot: Option<Dsv41CacheSnapshot>,
}

/// Decoded token-batch request shared by `ForwardTokens`, `SpecPrefetch`, and `ConsumeOrForward`.
struct TokenBatchRequest {
    start_pos: usize,
    wire_format: Dsv41WireFormat,
    record_rollback: bool,
    tokens: Vec<u32>,
}

fn decode_token_batch_request(payload: &[u8]) -> Result<TokenBatchRequest> {
    let mut r = ByteReader::new(payload);
    let start_pos = r.read_u32()? as usize;
    let wire_format = Dsv41WireFormat::from_u8(r.read_u8()?)?;
    let flags = r.read_u8()?;
    let n_tokens = r.read_u32()? as usize;
    let mut tokens = Vec::with_capacity(n_tokens);
    for _ in 0..n_tokens {
        tokens.push(r.read_u32()?);
    }
    Ok(TokenBatchRequest {
        start_pos,
        wire_format,
        record_rollback: (flags & FLAG_RECORD_ROLLBACK) != 0,
        tokens,
    })
}

fn encode_token_batch_request(
    tokens: &[u32],
    start_pos: usize,
    wire_format: Dsv41WireFormat,
    record_rollback_snapshot: bool,
) -> Result<Vec<u8>> {
    ensure!(
        !tokens.is_empty(),
        "token batch request requires >= 1 token"
    );
    let mut payload = Vec::with_capacity(10 + tokens.len() * 4);
    payload.extend_from_slice(&u32::try_from(start_pos)?.to_le_bytes());
    payload.push(wire_format as u8);
    payload.push(if record_rollback_snapshot {
        FLAG_RECORD_ROLLBACK
    } else {
        0
    });
    payload.extend_from_slice(&u32::try_from(tokens.len())?.to_le_bytes());
    for &tok in tokens {
        payload.extend_from_slice(&tok.to_le_bytes());
    }
    Ok(payload)
}

/// Standalone TCP server running DeepSeek-V4.1 Stage 0 (`layers 0..cut` + NVMe Engram) and
/// serving `Ping`, `ForwardTokens`, `Rollback`, `Reset`, `ReloadKernels`, `SpecPrefetch`,
/// `ConsumeOrForward`, and `Shutdown` RPCs over `TCP_NODELAY`.
pub struct Dsv41Stage0Server {
    exec: Stage0Executor,
    prefetch_slot: Option<SpecPrefetchSlot>,
    pipespec_stats: PipeSpecStats,
}

impl Dsv41Stage0Server {
    /// Creates a CPU-backed Stage 0 server (`weights.stage_start == 0`).
    pub fn from_cpu(engine: Arc<Dsv41CpuEngine>) -> Result<Self> {
        ensure!(
            engine.weights().stage_start == 0,
            "Dsv41Stage0Server requires stage_start == 0 (got {})",
            engine.weights().stage_start
        );
        let state = Box::new(engine.new_state()?);
        Ok(Self {
            exec: Stage0Executor::Cpu { engine, state },
            prefetch_slot: None,
            pipespec_stats: PipeSpecStats::default(),
        })
    }

    /// Creates a CUDA GPU-backed Stage 0 server (`engine.stage_start() == 0`).
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    pub fn from_cuda(engine: Arc<Dsv41CudaEngine>) -> Result<Self> {
        ensure!(
            engine.stage_start() == 0,
            "Dsv41Stage0Server requires stage_start == 0 (got {})",
            engine.stage_start()
        );
        let state = Box::new(engine.new_state()?);
        Ok(Self {
            exec: Stage0Executor::Cuda { engine, state },
            prefetch_slot: None,
            pipespec_stats: PipeSpecStats::default(),
        })
    }

    #[cfg(test)]
    fn from_simulated(delay: std::time::Duration, hc_mult: usize, hidden_size: usize) -> Self {
        Self {
            exec: Stage0Executor::Simulated(SimulatedStage0::new(delay, hc_mult, hidden_size)),
            prefetch_slot: None,
            pipespec_stats: PipeSpecStats::default(),
        }
    }

    /// Returns static stage geometry and current `seq_len`.
    #[must_use]
    pub fn info(&self) -> Dsv41Stage0Info {
        self.exec.info()
    }

    /// Returns cumulative `PipeSpec` hit/miss counters observed on this Stage-0 worker.
    #[must_use]
    pub const fn pipespec_stats(&self) -> PipeSpecStats {
        self.pipespec_stats
    }

    /// Discards any unconsumed speculative prefetch slot, rolling Stage-0 KV state back to its
    /// pre-prefetch watermark when `rollback == true`.
    fn discard_pending_prefetch(&mut self, rollback: bool) -> Result<()> {
        let Some(slot) = self.prefetch_slot.take() else {
            return Ok(());
        };
        if rollback {
            self.exec.rollback_to(slot.pre_prefetch_kv_len)?;
            self.exec.restore_cpu_snapshot(slot.saved_prev_snapshot);
        }
        Ok(())
    }

    /// Alias for [`Self::serve_stream`] handling one coordinator TCP connection until EOF or
    /// `Shutdown`.
    pub fn serve_stage0_connection(&mut self, stream: TcpStream) -> Result<bool> {
        self.serve_stream(stream)
    }

    /// Handles RPCs on a single coordinator TCP connection until EOF or `Shutdown`.
    ///
    /// Returns `Ok(true)` if the coordinator explicitly requested `Shutdown`, or `Ok(false)` if
    /// the peer disconnected cleanly.
    #[expect(
        clippy::too_many_lines,
        reason = "dispatches all Stage-0 wire opcodes including PipeSpec prefetch and consume-or-forward"
    )]
    pub fn serve_stream(&mut self, mut stream: TcpStream) -> Result<bool> {
        let _ = stream.set_nodelay(true);
        loop {
            let Some((opcode, payload)) = read_frame_opt(&mut stream)? else {
                let _ = self.discard_pending_prefetch(true);
                return Ok(false);
            };
            match opcode {
                Opcode::Ping => {
                    if let Err(err) = self.discard_pending_prefetch(true) {
                        let msg = format!("{err:#}");
                        write_frame(&mut stream, Opcode::RespErr, msg.as_bytes())?;
                        continue;
                    }
                    let info = self.exec.info();
                    let mut reply = Vec::with_capacity(24);
                    reply.extend_from_slice(&u32::try_from(info.stage_start)?.to_le_bytes());
                    reply.extend_from_slice(&u32::try_from(info.stage_end)?.to_le_bytes());
                    reply.extend_from_slice(&u32::try_from(info.num_hidden_layers)?.to_le_bytes());
                    reply.extend_from_slice(&u32::try_from(info.hc_mult)?.to_le_bytes());
                    reply.extend_from_slice(&u32::try_from(info.hidden_size)?.to_le_bytes());
                    reply.extend_from_slice(&u32::try_from(info.seq_len)?.to_le_bytes());
                    write_frame(&mut stream, Opcode::RespOk, &reply)?;
                }
                Opcode::ForwardTokens => {
                    let res = (|| -> Result<Vec<u8>> {
                        self.discard_pending_prefetch(true)?;
                        self.handle_forward_tokens(&payload)
                    })();
                    match res {
                        Ok(reply) => write_frame(&mut stream, Opcode::RespOk, &reply)?,
                        Err(err) => {
                            let msg = format!("{err:#}");
                            write_frame(&mut stream, Opcode::RespErr, msg.as_bytes())?;
                        }
                    }
                }
                Opcode::SpecPrefetch => {
                    // Asynchronous fire-and-forget speculative prefetch: no reply frame is sent
                    // on the wire so Stage 1 immediately overlaps layers `cut..N` on Host B with
                    // Stage 0 layers `0..cut` on Host A.
                    self.handle_spec_prefetch(&payload);
                }
                Opcode::ConsumeOrForward => {
                    let res = self.handle_consume_or_forward(&payload);
                    match res {
                        Ok(reply) => write_frame(&mut stream, Opcode::RespOk, &reply)?,
                        Err(err) => {
                            let msg = format!("{err:#}");
                            write_frame(&mut stream, Opcode::RespErr, msg.as_bytes())?;
                        }
                    }
                }
                Opcode::Rollback => {
                    let res = (|| -> Result<()> {
                        self.discard_pending_prefetch(true)?;
                        let mut r = ByteReader::new(&payload);
                        let new_len = r.read_u32()? as usize;
                        self.exec.rollback_to(new_len)
                    })();
                    match res {
                        Ok(()) => write_frame(&mut stream, Opcode::RespOk, &[])?,
                        Err(err) => {
                            let msg = format!("{err:#}");
                            write_frame(&mut stream, Opcode::RespErr, msg.as_bytes())?;
                        }
                    }
                }
                Opcode::Reset => {
                    let _ = self.discard_pending_prefetch(false);
                    match self.exec.reset() {
                        Ok(()) => write_frame(&mut stream, Opcode::RespOk, &[])?,
                        Err(err) => {
                            let msg = format!("{err:#}");
                            write_frame(&mut stream, Opcode::RespErr, msg.as_bytes())?;
                        }
                    }
                }
                Opcode::ReloadKernels => {
                    let res = (|| -> Result<f64> {
                        self.discard_pending_prefetch(true)?;
                        let raw = std::str::from_utf8(&payload)
                            .context("ReloadKernels jit_dir must be valid UTF-8")?
                            .trim();
                        let dir = (!raw.is_empty()).then(|| Path::new(raw));
                        self.exec.reload_kernels(dir)
                    })();
                    match res {
                        Ok(elapsed_ms) => {
                            write_frame(&mut stream, Opcode::RespOk, &elapsed_ms.to_le_bytes())?;
                        }
                        Err(err) => {
                            let msg = format!("{err:#}");
                            write_frame(&mut stream, Opcode::RespErr, msg.as_bytes())?;
                        }
                    }
                }
                Opcode::Shutdown => {
                    let _ = self.discard_pending_prefetch(false);
                    write_frame(&mut stream, Opcode::RespOk, &[])?;
                    return Ok(true);
                }
                Opcode::RespOk | Opcode::RespErr => {
                    write_frame(
                        &mut stream,
                        Opcode::RespErr,
                        b"unexpected response opcode from client",
                    )?;
                }
            }
        }
    }

    fn handle_forward_tokens(&mut self, payload: &[u8]) -> Result<Vec<u8>> {
        let req = decode_token_batch_request(payload)?;
        let boundary = self
            .exec
            .forward_tokens(&req.tokens, req.start_pos, req.record_rollback)?;
        encode_boundary_payload(&boundary, req.wire_format)
    }

    fn handle_spec_prefetch(&mut self, payload: &[u8]) {
        self.pipespec_stats.prefetches_submitted += 1;
        if self.discard_pending_prefetch(true).is_err() {
            self.prefetch_slot = None;
            return;
        }
        let Ok(req) = decode_token_batch_request(payload) else {
            return;
        };
        let pre_prefetch_kv_len = self.exec.info().seq_len;
        // Only run speculative prefetch directly on top of the current watermark so rollback back
        // to `pre_prefetch_kv_len` is always 100% lossless and never destroys committed tokens.
        if req.tokens.is_empty() || req.start_pos != pre_prefetch_kv_len {
            return;
        }
        let saved_prev_snapshot = self.exec.take_cpu_snapshot();
        // Always record a rollback snapshot for the speculative prefetch so any miss can rewind
        // back to `pre_prefetch_kv_len` bit-exactly.
        if let Ok(boundary) = self.exec.forward_tokens(&req.tokens, req.start_pos, true) {
            if let Ok(encoded_boundary) = encode_boundary_payload(&boundary, req.wire_format) {
                self.prefetch_slot = Some(SpecPrefetchSlot {
                    pre_prefetch_kv_len,
                    expected_pos: req.start_pos,
                    pred_tokens: req.tokens,
                    wire_format: req.wire_format,
                    boundary,
                    encoded_boundary,
                    saved_prev_snapshot,
                });
            } else {
                let _ = self.exec.rollback_to(pre_prefetch_kv_len);
                self.exec.restore_cpu_snapshot(saved_prev_snapshot);
            }
        } else {
            if self.exec.info().seq_len != pre_prefetch_kv_len {
                let _ = self.exec.rollback_to(pre_prefetch_kv_len);
            }
            self.exec.restore_cpu_snapshot(saved_prev_snapshot);
        }
    }

    fn handle_consume_or_forward(&mut self, payload: &[u8]) -> Result<Vec<u8>> {
        let req = decode_token_batch_request(payload)?;
        ensure!(
            !req.tokens.is_empty(),
            "consume_or_forward_tokens requires >= 1 token"
        );
        if let Some(slot) = self.prefetch_slot.take() {
            if slot.expected_pos == req.start_pos && slot.pred_tokens == req.tokens {
                self.pipespec_stats.hits += 1;
                let encoded = if slot.wire_format == req.wire_format {
                    slot.encoded_boundary
                } else {
                    encode_boundary_payload(&slot.boundary, req.wire_format)?
                };
                let mut reply = Vec::with_capacity(1 + encoded.len());
                reply.push(1u8);
                reply.extend_from_slice(&encoded);
                return Ok(reply);
            }
            // Prefix or full miss: roll Stage 0 KV cache cleanly back to its pre-prefetch
            // watermark and restore any prior snapshot before executing the real token batch.
            self.exec.rollback_to(slot.pre_prefetch_kv_len)?;
            self.exec.restore_cpu_snapshot(slot.saved_prev_snapshot);
        }

        self.pipespec_stats.misses += 1;
        let cur_len = self.exec.info().seq_len;
        if req.start_pos < cur_len {
            self.exec.rollback_to(req.start_pos)?;
        }
        let boundary = self
            .exec
            .forward_tokens(&req.tokens, req.start_pos, req.record_rollback)?;
        let encoded = encode_boundary_payload(&boundary, req.wire_format)?;
        let mut reply = Vec::with_capacity(1 + encoded.len());
        reply.push(0u8);
        reply.extend_from_slice(&encoded);
        Ok(reply)
    }

    /// Accepts coordinator TCP connections in a loop until a client sends `Shutdown`.
    pub fn serve_forever(&mut self, listener: &TcpListener) -> Result<()> {
        for incoming in listener.incoming() {
            let stream = incoming.context("accepting DeepSeek-V4.1 coordinator TCP connection")?;
            match self.serve_stream(stream) {
                Ok(true) => break,
                Ok(false) | Err(_) => {
                    // Clean up any speculative prefetch left in flight by a disconnected
                    // coordinator before accepting the next session.
                    let _ = self.discard_pending_prefetch(true);
                }
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Stage 0 Client (Host B Coordinator -> Host A Stage 0 Worker)
// ---------------------------------------------------------------------------

/// Low-latency `TCP_NODELAY` client connecting a Stage-1 coordinator (Host B) to a remote
/// [`Dsv41Stage0Server`] (Host A), with built-in `PipeSpec` asynchronous Stage-0 prefetch overlap.
pub struct Dsv41Stage0Client {
    stream: TcpStream,
    wire_format: Dsv41WireFormat,
    remote_info: Dsv41Stage0Info,
    pipespec_stats: PipeSpecStats,
}

/// Alias emphasizing the `PipeSpec`-capable pipelined Stage-0 client API.
pub type PipelinedStage0Client = Dsv41Stage0Client;

impl Dsv41Stage0Client {
    /// Connects to a remote [`Dsv41Stage0Server`], enables `TCP_NODELAY`, and performs an initial
    /// `Ping` handshake to validate remote stage geometry.
    pub fn connect<A: ToSocketAddrs>(addr: A, wire_format: Dsv41WireFormat) -> Result<Self> {
        let stream = TcpStream::connect(addr).context("connecting to DeepSeek-V4.1 stage0 peer")?;
        Self::from_stream(stream, wire_format)
    }

    /// Wraps an already-connected [`TcpStream`], enables `TCP_NODELAY`, and queries `Ping`.
    pub fn from_stream(stream: TcpStream, wire_format: Dsv41WireFormat) -> Result<Self> {
        stream
            .set_nodelay(true)
            .context("enabling TCP_NODELAY on DeepSeek-V4.1 stage0 client")?;
        let mut client = Self {
            stream,
            wire_format,
            remote_info: Dsv41Stage0Info {
                stage_start: 0,
                stage_end: 0,
                num_hidden_layers: 0,
                hc_mult: 0,
                hidden_size: 0,
                seq_len: 0,
            },
            pipespec_stats: PipeSpecStats::default(),
        };
        let info = client.ping()?;
        ensure!(
            info.stage_start == 0 && info.stage_end > 0,
            "remote DeepSeek-V4.1 worker is not a valid stage 0 (got {}..{})",
            info.stage_start,
            info.stage_end
        );
        client.remote_info = info;
        Ok(client)
    }

    /// Stage range and geometry reported by the remote Stage-0 worker on connect.
    #[must_use]
    pub const fn remote_info(&self) -> Dsv41Stage0Info {
        self.remote_info
    }

    /// Active wire encoding format for returning `h` from Stage 0.
    #[must_use]
    pub const fn wire_format(&self) -> Dsv41WireFormat {
        self.wire_format
    }

    /// Switches the wire encoding format (`Bf16`, `Fp8E4m3`, or `F32`) for subsequent requests.
    pub const fn set_wire_format(&mut self, wire_format: Dsv41WireFormat) {
        self.wire_format = wire_format;
    }

    /// Returns cumulative `PipeSpec` prefetch, hit, and miss counters on this client.
    #[must_use]
    pub const fn pipespec_stats(&self) -> PipeSpecStats {
        self.pipespec_stats
    }

    /// Resets the client-side `PipeSpec` statistics counters to zero.
    pub const fn reset_pipespec_stats(&mut self) {
        self.pipespec_stats = PipeSpecStats {
            prefetches_submitted: 0,
            hits: 0,
            misses: 0,
        };
    }

    fn rpc(&mut self, opcode: Opcode, payload: &[u8]) -> Result<Vec<u8>> {
        write_frame(&mut self.stream, opcode, payload)?;
        let (resp_op, resp_payload) = read_frame_opt(&mut self.stream)?
            .ok_or_else(|| anyhow::anyhow!("remote DeepSeek-V4.1 stage0 peer closed connection"))?;
        match resp_op {
            Opcode::RespOk => Ok(resp_payload),
            Opcode::RespErr => {
                let msg = String::from_utf8_lossy(&resp_payload);
                bail!("remote DeepSeek-V4.1 stage0 error: {msg}");
            }
            other => bail!("unexpected reply opcode {other:?} from DeepSeek-V4.1 stage0 peer"),
        }
    }

    /// Queries the remote Stage-0 worker's stage range, geometry, and current `seq_len`.
    pub fn ping(&mut self) -> Result<Dsv41Stage0Info> {
        let reply = self.rpc(Opcode::Ping, &[])?;
        let mut r = ByteReader::new(&reply);
        let info = Dsv41Stage0Info {
            stage_start: r.read_u32()? as usize,
            stage_end: r.read_u32()? as usize,
            num_hidden_layers: r.read_u32()? as usize,
            hc_mult: r.read_u32()? as usize,
            hidden_size: r.read_u32()? as usize,
            seq_len: r.read_u32()? as usize,
        };
        self.remote_info = info;
        Ok(info)
    }

    /// Runs remote Stage 0 (`layers 0..cut` + NVMe Engram) on `tokens` starting at `start_pos`
    /// and returns the decoded [`Dsv41StageBoundary`] (`h` + exact `f32` `pre_mix`).
    pub fn forward_tokens(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        record_rollback_snapshot: bool,
    ) -> Result<Dsv41StageBoundary> {
        let payload = encode_token_batch_request(
            tokens,
            start_pos,
            self.wire_format,
            record_rollback_snapshot,
        )?;
        let reply = self.rpc(Opcode::ForwardTokens, &payload)?;
        decode_boundary_payload(&reply)
    }

    /// Submits a non-blocking `PipeSpec` speculative Stage-0 prefetch (`OP_SPEC_PREFETCH`) for
    /// the predicted next round `(expected_pos, pred_tokens)`.
    ///
    /// Returns immediately after flushing the small framed token batch over `TCP_NODELAY` so
    /// Host B can overlap Stage-1 (`layers cut..N`) compute with Host A's Stage-0 (`0..cut`)
    /// execution in parallel. Call [`Self::consume_or_forward_tokens`] (or
    /// [`Self::take_or_forward_tokens`]) when the actual next-round tokens are known.
    pub fn submit_spec_prefetch(
        &mut self,
        pred_tokens: &[u32],
        expected_pos: usize,
        record_rollback_snapshot: bool,
    ) -> Result<()> {
        let payload = encode_token_batch_request(
            pred_tokens,
            expected_pos,
            self.wire_format,
            record_rollback_snapshot,
        )?;
        write_frame(&mut self.stream, Opcode::SpecPrefetch, &payload)?;
        self.pipespec_stats.prefetches_submitted += 1;
        Ok(())
    }

    /// Consumes a matching prefetched Stage-0 boundary in `0 ms` wait (`hit == true`) or
    /// transparently rolls Stage 0 back to its pre-prefetch KV watermark and runs
    /// `forward_tokens(actual_tokens, actual_pos)` (`hit == false`), preserving 100% bit-exact
    /// lossless parity.
    ///
    /// Returns `(boundary, was_pipespec_hit)`.
    pub fn consume_or_forward_tokens(
        &mut self,
        actual_tokens: &[u32],
        actual_pos: usize,
        record_rollback_snapshot: bool,
    ) -> Result<(Dsv41StageBoundary, bool)> {
        let payload = encode_token_batch_request(
            actual_tokens,
            actual_pos,
            self.wire_format,
            record_rollback_snapshot,
        )?;
        let reply = self.rpc(Opcode::ConsumeOrForward, &payload)?;
        ensure!(
            !reply.is_empty(),
            "empty ConsumeOrForward reply from DeepSeek-V4.1 stage0 peer"
        );
        let was_hit = reply[0] != 0;
        if was_hit {
            self.pipespec_stats.hits += 1;
        } else {
            self.pipespec_stats.misses += 1;
        }
        let boundary = decode_boundary_payload(&reply[1..])?;
        Ok((boundary, was_hit))
    }

    /// Convenience wrapper around [`Self::consume_or_forward_tokens`] returning only the
    /// [`Dsv41StageBoundary`].
    pub fn take_or_forward_tokens(
        &mut self,
        actual_tokens: &[u32],
        actual_pos: usize,
        record_rollback_snapshot: bool,
    ) -> Result<Dsv41StageBoundary> {
        let (boundary, _hit) =
            self.consume_or_forward_tokens(actual_tokens, actual_pos, record_rollback_snapshot)?;
        Ok(boundary)
    }

    /// Sends a 4-byte `Rollback` RPC rewinding Stage 0's SWA, Compressor, Indexer, and Engram
    /// caches back to `new_len`.
    pub fn rollback_to(&mut self, new_len: usize) -> Result<()> {
        let payload = u32::try_from(new_len)?.to_le_bytes();
        let _ = self.rpc(Opcode::Rollback, &payload)?;
        Ok(())
    }

    /// Resets Stage 0 caches for a fresh sequence.
    pub fn reset(&mut self) -> Result<()> {
        let _ = self.rpc(Opcode::Reset, &[])?;
        Ok(())
    }

    /// Hot-reloads the remote Stage-0 worker's Laminar CUDA kernels in `< 50 ms` while keeping
    /// all Stage-0 weights resident (`jit_dir = None` reloads from `KernelJitCache::default_root()`).
    ///
    /// Returns the remote worker's reload elapsed time in milliseconds.
    pub fn reload_kernels(&mut self, jit_dir: Option<&str>) -> Result<f64> {
        let payload = jit_dir.unwrap_or("").trim().as_bytes();
        let reply = self.rpc(Opcode::ReloadKernels, payload)?;
        let mut r = ByteReader::new(&reply);
        let bytes = r.read_bytes(8)?;
        let arr: [u8; 8] = bytes.try_into().expect("8 bytes read");
        Ok(f64::from_le_bytes(arr))
    }

    /// Requests graceful shutdown of the remote Stage-0 worker.
    pub fn shutdown(&mut self) -> Result<()> {
        let _ = self.rpc(Opcode::Shutdown, &[])?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::{
        thread,
        time::{Duration, Instant},
    };

    use super::*;
    use crate::dsv41::{Dsv41Config, Dsv41ModelWeights};

    fn assert_boundary_bit_exact(actual: &Dsv41StageBoundary, expected: &Dsv41StageBoundary) {
        assert_eq!(actual.seq_len, expected.seq_len);
        assert_eq!(actual.hc_mult, expected.hc_mult);
        assert_eq!(actual.dim, expected.dim);
        assert_eq!(actual.pre_mix.len(), expected.pre_mix.len());
        assert_eq!(actual.h.len(), expected.h.len());
        for (i, (&a, &b)) in actual.pre_mix.iter().zip(&expected.pre_mix).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "pre_mix[{i}] mismatch: actual={a} expected={b}"
            );
        }
        for (i, (&a, &b)) in actual.h.iter().zip(&expected.h).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "h[{i}] mismatch: actual={a} expected={b}"
            );
        }
    }

    /// Verifies 100% bit-exact Stage-0 output on real `Dsv41CpuEngine` across:
    /// 1. Exact `PipeSpec` hit (`actual == pred`)
    /// 2. Partial-prefix miss (`actual[..2] == pred[..2]`, `actual[2..] != pred[2..]`)
    /// 3. Full miss (`actual != pred` at every position)
    /// 4. Double-rollback miss (`actual_pos < pre_prefetch_kv_len` after round `t` partial accept)
    /// 5. Unconsumed prefetch hygiene when followed by `Ping` / legacy `ForwardTokens`
    #[test]
    fn pipespec_bit_exact_hit_partial_miss_full_miss_and_rollback() {
        let cfg = Dsv41Config::synthetic_small();
        let full_weights = Arc::new(Dsv41ModelWeights::new_synthetic(&cfg, 7331));
        let stage0_weights = Arc::new(full_weights.slice_stage(0, 4).expect("slice stage 0..4"));

        let s0_server_engine = Arc::new(Dsv41CpuEngine::new(Arc::clone(&stage0_weights)).unwrap());
        let s0_ref_engine = Arc::new(Dsv41CpuEngine::new(stage0_weights).unwrap());

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind 127.0.0.1:0");
        let addr = listener.local_addr().expect("local_addr");
        let server_thread = thread::spawn(move || {
            let mut server = Dsv41Stage0Server::from_cpu(s0_server_engine).expect("stage0 server");
            let (stream, _) = listener.accept().expect("accept");
            let shutdown = server
                .serve_stage0_connection(stream)
                .expect("serve_stage0_connection");
            assert!(shutdown);
            server.pipespec_stats()
        });

        let mut client =
            PipelinedStage0Client::connect(addr, Dsv41WireFormat::F32).expect("connect");
        let mut ref_state = s0_ref_engine.new_state().unwrap();
        let ref_forward =
            |state: &mut Dsv41State, tokens: &[u32], pos: usize| -> Dsv41StageBoundary {
                let opts = Dsv41CaptureOpts {
                    record_rollback_snapshot: true,
                    ..Dsv41CaptureOpts::default()
                };
                s0_ref_engine
                    .forward_stage(state, Some(tokens), None, pos, &opts)
                    .unwrap()
                    .boundary
            };

        // Round 0: prompt prefill via legacy `forward_tokens` (backward compatibility).
        let prompt = [3u32, 7, 11, 13, 17];
        let b0 = client.forward_tokens(&prompt, 0, true).unwrap();
        let b0_ref = ref_forward(&mut ref_state, &prompt, 0);
        assert_boundary_bit_exact(&b0, &b0_ref);

        // Round 1: EXACT HIT (`actual == pred`, pos = 5).
        let r1_toks = [19u32, 23, 29, 31];
        client.submit_spec_prefetch(&r1_toks, 5, true).unwrap();
        let (b1, hit1) = client.consume_or_forward_tokens(&r1_toks, 5, true).unwrap();
        assert!(hit1, "round 1 should be a PipeSpec hit");
        let b1_ref = ref_forward(&mut ref_state, &r1_toks, 5);
        assert_boundary_bit_exact(&b1, &b1_ref);

        // Round 2: PARTIAL-PREFIX MISS (first 2 tokens match, last 2 diverge, pos = 9).
        let r2_pred = [37u32, 41, 43, 47];
        let r2_actual = [37u32, 41, 5, 9];
        client.submit_spec_prefetch(&r2_pred, 9, true).unwrap();
        let (b2, hit2) = client
            .consume_or_forward_tokens(&r2_actual, 9, true)
            .unwrap();
        assert!(!hit2, "round 2 should be a PipeSpec partial-prefix miss");
        let b2_ref = ref_forward(&mut ref_state, &r2_actual, 9);
        assert_boundary_bit_exact(&b2, &b2_ref);

        // Round 3: FULL MISS (every token diverges, pos = 13).
        let r3_pred = [51u32, 53, 57, 59];
        let r3_actual = [2u32, 4, 6, 8];
        client.submit_spec_prefetch(&r3_pred, 13, true).unwrap();
        let (b3, hit3) = client
            .consume_or_forward_tokens(&r3_actual, 13, true)
            .unwrap();
        assert!(!hit3, "round 3 should be a PipeSpec full miss");
        let b3_ref = ref_forward(&mut ref_state, &r3_actual, 13);
        assert_boundary_bit_exact(&b3, &b3_ref);

        // Round 4: DOUBLE-ROLLBACK MISS (prefetch speculated all 4 tokens from round 3 accepted
        // at pos=17, but round 3 actually only accepted 2 tokens -> actual_pos=15!).
        let r4_pred = [61u32, 62, 63];
        let r4_actual = [12u32, 14, 16];
        client.submit_spec_prefetch(&r4_pred, 17, true).unwrap();
        let (b4, hit4) = client
            .consume_or_forward_tokens(&r4_actual, 15, true)
            .unwrap();
        assert!(!hit4, "round 4 should be a PipeSpec rollback miss");
        ref_state.rollback_to(15).unwrap();
        let b4_ref = ref_forward(&mut ref_state, &r4_actual, 15);
        assert_boundary_bit_exact(&b4, &b4_ref);

        // Round 5: Abandoned prefetch followed by `ping()` + legacy `forward_tokens` must roll
        // back the unconsumed prefetch and report exact committed `seq_len == 18`.
        client.submit_spec_prefetch(&[1u32, 2], 18, true).unwrap();
        let info = client.ping().unwrap();
        assert_eq!(info.seq_len, 18);
        let r5_toks = [21u32, 22];
        let b5 = client.forward_tokens(&r5_toks, 18, true).unwrap();
        let b5_ref = ref_forward(&mut ref_state, &r5_toks, 18);
        assert_boundary_bit_exact(&b5, &b5_ref);

        // Round 6: Exact hit after format switch (`F32` prefetch -> `Bf16` consume) + `take_or_forward_tokens`.
        let r6_toks = [25u32, 26, 27];
        client.submit_spec_prefetch(&r6_toks, 20, true).unwrap();
        client.set_wire_format(Dsv41WireFormat::Bf16);
        let b6 = client.take_or_forward_tokens(&r6_toks, 20, true).unwrap();
        let b6_ref = ref_forward(&mut ref_state, &r6_toks, 20);
        assert_eq!(b6.h.len(), b6_ref.h.len());
        for (&a, &b) in b6.h.iter().zip(&b6_ref.h) {
            let b_bf16 = bf16_to_f32(f32_to_bf16(b));
            assert_eq!(a.to_bits(), b_bf16.to_bits());
        }

        let client_stats = client.pipespec_stats();
        assert_eq!(client_stats.prefetches_submitted, 6);
        assert_eq!(client_stats.hits, 2);
        assert_eq!(client_stats.misses, 3);
        assert!((client_stats.hit_rate() - 0.4).abs() < 1e-12);

        client.shutdown().unwrap();
        let server_stats = server_thread.join().expect("server thread join");
        assert_eq!(server_stats, client_stats);
    }

    /// Proves true wall-clock Stage-0 / Stage-1 concurrency overlap over real multi-threaded TCP:
    /// with simulated `30 ms` Stage-0 + `30 ms` Stage-1 work per round, 5 pipelined rounds finish
    /// in `~180–210 ms` vs `~300 ms` sequential (`~1.5–1.7×` speedup) with 100% bit-exact outputs.
    #[test]
    fn pipespec_true_concurrency_wall_time_overlap() {
        let stage0_work = Duration::from_millis(30);
        let stage1_work = Duration::from_millis(30);
        let rounds: Vec<Vec<u32>> = (0..5u32)
            .map(|r| vec![r * 10 + 1, r * 10 + 2, r * 10 + 3, r * 10 + 4])
            .collect();

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind 127.0.0.1:0");
        let addr = listener.local_addr().expect("local_addr");
        let server_thread = thread::spawn(move || {
            let mut server = Dsv41Stage0Server::from_simulated(stage0_work, 4, 32);
            let (stream, _) = listener.accept().expect("accept");
            let shutdown = server
                .serve_stage0_connection(stream)
                .expect("serve_stage0_connection");
            assert!(shutdown);
            server.pipespec_stats()
        });

        let mut client =
            PipelinedStage0Client::connect(addr, Dsv41WireFormat::F32).expect("connect");

        // 1. Sequential baseline (5 rounds * (30 ms Stage 0 + 30 ms Stage 1) ~= 300 ms).
        let t_seq0 = Instant::now();
        let mut seq_outputs = Vec::with_capacity(rounds.len());
        let mut pos = 0usize;
        for batch in &rounds {
            let boundary = client.forward_tokens(batch, pos, true).unwrap();
            thread::sleep(stage1_work);
            seq_outputs.push(boundary);
            pos += batch.len();
        }
        let seq_ms = t_seq0.elapsed().as_secs_f64() * 1e3;

        // Reset Stage 0 for pipelined run.
        client.reset().unwrap();

        // 2. Pipelined (`PipeSpec`) run: while Stage 1 computes round `r`, Stage 0 concurrently
        //    prefetches round `r + 1` over TCP (30 ms initial Stage 0 + 5 * 30 ms ~= 180 ms).
        let t_pipe0 = Instant::now();
        let mut pipe_outputs = Vec::with_capacity(rounds.len());
        let mut pos = 0usize;
        for (i, batch) in rounds.iter().enumerate() {
            let boundary = if i == 0 {
                client.forward_tokens(batch, pos, true).unwrap()
            } else {
                let (b, was_hit) = client.consume_or_forward_tokens(batch, pos, true).unwrap();
                assert!(was_hit, "round {i} should hit PipeSpec mailbox");
                b
            };
            let next_pos = pos + batch.len();
            if let Some(next_batch) = rounds.get(i + 1) {
                client
                    .submit_spec_prefetch(next_batch, next_pos, true)
                    .unwrap();
            }
            thread::sleep(stage1_work);
            pipe_outputs.push(boundary);
            pos = next_pos;
        }
        let pipe_ms = t_pipe0.elapsed().as_secs_f64() * 1e3;
        let speedup = seq_ms / pipe_ms;

        eprintln!(
            "[PipeSpec overlap] sequential={seq_ms:.1} ms, pipelined={pipe_ms:.1} ms, speedup={speedup:.2}x"
        );

        // Verify 100% bit-exact boundary parity across all 5 rounds.
        for (i, (p, s)) in pipe_outputs.iter().zip(&seq_outputs).enumerate() {
            assert_eq!(p.seq_len, s.seq_len, "round {i} seq_len mismatch");
            assert_boundary_bit_exact(p, s);
        }

        // Verify genuine wall-time overlap: pipelined must beat sequential by >= 1.35x
        // (theoretical ideal for 5 equal stages is 300 / 180 = 1.67x).
        assert!(
            speedup >= 1.35,
            "expected PipeSpec overlap speedup >= 1.35x, got {speedup:.2}x \
             (seq={seq_ms:.1} ms, pipe={pipe_ms:.1} ms)"
        );

        let stats = client.pipespec_stats();
        assert_eq!(stats.prefetches_submitted, 4);
        assert_eq!(stats.hits, 4);
        assert_eq!(stats.misses, 0);

        client.shutdown().unwrap();
        let server_stats = server_thread.join().expect("server thread join");
        assert_eq!(server_stats, stats);
    }
}
