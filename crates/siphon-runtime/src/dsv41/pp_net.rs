//! Low-latency binary-framed `TCP_NODELAY` pipeline-parallel Stage-0 RPC protocol for
//! DeepSeek-V4.1-Flash across 2-host LAN/RDMA clusters (e.g., 2× DGX Spark).
//!
//! Architecture:
//! - **Stage 0 Worker (Host A, layers `0..cut`, NVMe Engram)**: runs [`Dsv41Stage0Server`] backed
//!   by [`Dsv41CudaEngine`] (Linux/Windows) or [`Dsv41CpuEngine`] (CPU/macOS).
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
    dsv41::cpu::{Dsv41CaptureOpts, Dsv41CpuEngine, Dsv41StageBoundary, Dsv41State},
};

/// Wire protocol magic header (`"DS41"`).
const DSV41_WIRE_MAGIC: [u8; 4] = *b"DS41";
/// Wire protocol version.
const DSV41_WIRE_VERSION: u8 = 1;
/// Defensive upper bound on a single framed message payload (`512 MiB`).
const MAX_FRAME_BYTES: usize = 512 * 1024 * 1024;
/// Flag bit in `ForwardTokens` requesting Stage 0 to record a rollback snapshot.
const FLAG_RECORD_ROLLBACK: u8 = 1 << 0;

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Opcode {
    Ping = 0x01,
    ForwardTokens = 0x02,
    Rollback = 0x03,
    Reset = 0x04,
    Shutdown = 0x05,
    ReloadKernels = 0x06,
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
            0x80 => Ok(Self::RespOk),
            0xFF => Ok(Self::RespErr),
            other => bail!("unknown DeepSeek-V4.1 PP wire opcode 0x{other:02X}"),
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
        }
    }

    fn rollback_to(&mut self, new_len: usize) -> Result<()> {
        match self {
            Self::Cpu { state, .. } => state.rollback_to(new_len),
            #[cfg(any(target_os = "linux", target_os = "windows"))]
            Self::Cuda { state, .. } => state.rollback_to(new_len),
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
        }
    }
}

/// Standalone TCP server running DeepSeek-V4.1 Stage 0 (`layers 0..cut` + NVMe Engram) and
/// serving `Ping`, `ForwardTokens`, `Rollback`, `Reset`, and `Shutdown` RPCs over `TCP_NODELAY`.
pub struct Dsv41Stage0Server {
    exec: Stage0Executor,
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
        })
    }

    /// Returns static stage geometry and current `seq_len`.
    #[must_use]
    pub fn info(&self) -> Dsv41Stage0Info {
        self.exec.info()
    }

    /// Handles RPCs on a single coordinator TCP connection until EOF or `Shutdown`.
    ///
    /// Returns `Ok(true)` if the coordinator explicitly requested `Shutdown`, or `Ok(false)` if
    /// the peer disconnected cleanly.
    pub fn serve_stream(&mut self, mut stream: TcpStream) -> Result<bool> {
        let _ = stream.set_nodelay(true);
        loop {
            let Some((opcode, payload)) = read_frame_opt(&mut stream)? else {
                return Ok(false);
            };
            match opcode {
                Opcode::Ping => {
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
                    let res = self.handle_forward_tokens(&payload);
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
                Opcode::Reset => match self.exec.reset() {
                    Ok(()) => write_frame(&mut stream, Opcode::RespOk, &[])?,
                    Err(err) => {
                        let msg = format!("{err:#}");
                        write_frame(&mut stream, Opcode::RespErr, msg.as_bytes())?;
                    }
                },
                Opcode::ReloadKernels => {
                    let res = (|| -> Result<f64> {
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
        let mut r = ByteReader::new(payload);
        let start_pos = r.read_u32()? as usize;
        let wire_format = Dsv41WireFormat::from_u8(r.read_u8()?)?;
        let flags = r.read_u8()?;
        let n_tokens = r.read_u32()? as usize;
        let mut tokens = Vec::with_capacity(n_tokens);
        for _ in 0..n_tokens {
            tokens.push(r.read_u32()?);
        }
        let record_rollback = (flags & FLAG_RECORD_ROLLBACK) != 0;
        let boundary = self
            .exec
            .forward_tokens(&tokens, start_pos, record_rollback)?;
        encode_boundary_payload(&boundary, wire_format)
    }

    /// Accepts coordinator TCP connections in a loop until a client sends `Shutdown`.
    pub fn serve_forever(&mut self, listener: &TcpListener) -> Result<()> {
        for incoming in listener.incoming() {
            let stream = incoming.context("accepting DeepSeek-V4.1 coordinator TCP connection")?;
            let shutdown = self.serve_stream(stream)?;
            if shutdown {
                break;
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Stage 0 Client (Host B Coordinator -> Host A Stage 0 Worker)
// ---------------------------------------------------------------------------

/// Low-latency `TCP_NODELAY` client connecting a Stage-1 coordinator (Host B) to a remote
/// [`Dsv41Stage0Server`] (Host A).
pub struct Dsv41Stage0Client {
    stream: TcpStream,
    wire_format: Dsv41WireFormat,
    remote_info: Dsv41Stage0Info,
}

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
        ensure!(!tokens.is_empty(), "forward_tokens requires >= 1 token");
        let mut payload = Vec::with_capacity(10 + tokens.len() * 4);
        payload.extend_from_slice(&u32::try_from(start_pos)?.to_le_bytes());
        payload.push(self.wire_format as u8);
        payload.push(if record_rollback_snapshot {
            FLAG_RECORD_ROLLBACK
        } else {
            0
        });
        payload.extend_from_slice(&u32::try_from(tokens.len())?.to_le_bytes());
        for &tok in tokens {
            payload.extend_from_slice(&tok.to_le_bytes());
        }
        let reply = self.rpc(Opcode::ForwardTokens, &payload)?;
        decode_boundary_payload(&reply)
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
