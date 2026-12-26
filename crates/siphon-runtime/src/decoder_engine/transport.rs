//! Inter-stage transport layer for multi-device and multi-machine pipeline parallelism.
//!
//! Defines [`StageTransport`] plus two concrete implementations sharing a single worker state
//! machine:
//! - [`LocalChannelTransport`]: dedicated OS thread per stage over bounded `sync_channel`s
//!   (ideal for same-node multi-GPU CUDA or multi-stage local execution where contexts must stay
//!   thread-local),
//! - [`TcpStageTransport`] + [`serve_tcp_stage_worker`]: compact little-endian binary protocol
//!   over `TCP_NODELAY` sockets for multi-machine LAN pipeline parallelism, supporting both
//!   lossless [`ActivationWireFormat::Bf16`] and 2x-compressed [`ActivationWireFormat::Fp8E4m3`].

use std::{
    collections::{HashMap, HashSet},
    io::{ErrorKind, Read as _, Write as _},
    net::{TcpListener, TcpStream, ToSocketAddrs},
    sync::mpsc::{self, SyncSender},
    thread::{self, JoinHandle},
};

use anyhow::{Context as _, Result, anyhow, bail, ensure};
use laminar_runtime::cpu_rust::{FP8_E4M3_LUT, bf16_to_f32, f32_to_bf16};
use siphon::DecoderKvMode;

use crate::{
    decoder_engine::{DecoderBackend, DecoderKvAddressing, StageInput, StageRange},
    kv_pool::SwaPrefixSnapshot,
};

/// Wire protocol magic header (`"SP"` = Siphon Pipeline).
const WIRE_MAGIC: [u8; 2] = *b"SP";
/// Wire protocol version.
const WIRE_VERSION: u8 = 1;
/// Defensive upper bound on a single TCP frame payload (512 MiB).
const MAX_FRAME_BYTES: usize = 512 * 1024 * 1024;

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Opcode {
    Hello = 0x01,
    ForwardChunk = 0x02,
    ResetSlot = 0x03,
    SaveSnapshot = 0x04,
    RestoreSnapshot = 0x05,
    EvictSnapshot = 0x06,
    Shutdown = 0x07,
    RdmaHandshake = 0x08,
    RdmaReady = 0x09,
    ForwardChunkRdma = 0x0A,
    RespOk = 0x80,
    RespErr = 0xFF,
}

impl Opcode {
    fn from_u8(v: u8) -> Result<Self> {
        match v {
            0x01 => Ok(Self::Hello),
            0x02 => Ok(Self::ForwardChunk),
            0x03 => Ok(Self::ResetSlot),
            0x04 => Ok(Self::SaveSnapshot),
            0x05 => Ok(Self::RestoreSnapshot),
            0x06 => Ok(Self::EvictSnapshot),
            0x07 => Ok(Self::Shutdown),
            0x08 => Ok(Self::RdmaHandshake),
            0x09 => Ok(Self::RdmaReady),
            0x0A => Ok(Self::ForwardChunkRdma),
            0x80 => Ok(Self::RespOk),
            0xFF => Ok(Self::RespErr),
            other => bail!("unknown pipeline wire opcode 0x{other:02X}"),
        }
    }
}

/// Owned counterpart of [`DecoderKvAddressing`] suitable for channel and network transport.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OwnedKvAddressing {
    /// Single-slot prefill or single-token decode.
    SingleSlot {
        slot: usize,
        pos0: usize,
        global_base: usize,
        global_limit: usize,
    },
    /// Multi-slot continuous-batching decode (`1` token per active slot).
    BatchedSlots {
        slots: Vec<usize>,
        positions: Vec<usize>,
        global_bases: Vec<usize>,
        global_limits: Vec<usize>,
    },
}

impl OwnedKvAddressing {
    /// Clones a borrowed [`DecoderKvAddressing`] into an owned representation.
    #[must_use]
    pub fn from_borrowed(kv: DecoderKvAddressing<'_>) -> Self {
        match kv {
            DecoderKvAddressing::SingleSlot {
                slot,
                pos0,
                global_base,
                global_limit,
            } => Self::SingleSlot {
                slot,
                pos0,
                global_base,
                global_limit,
            },
            DecoderKvAddressing::BatchedSlots {
                slots,
                positions,
                global_bases,
                global_limits,
            } => Self::BatchedSlots {
                slots: slots.to_vec(),
                positions: positions.to_vec(),
                global_bases: global_bases.to_vec(),
                global_limits: global_limits.to_vec(),
            },
        }
    }

    /// Borrows this owned addressing as a [`DecoderKvAddressing`].
    #[must_use]
    pub fn as_borrowed(&self) -> DecoderKvAddressing<'_> {
        match self {
            Self::SingleSlot {
                slot,
                pos0,
                global_base,
                global_limit,
            } => DecoderKvAddressing::SingleSlot {
                slot: *slot,
                pos0: *pos0,
                global_base: *global_base,
                global_limit: *global_limit,
            },
            Self::BatchedSlots {
                slots,
                positions,
                global_bases,
                global_limits,
            } => DecoderKvAddressing::BatchedSlots {
                slots,
                positions,
                global_bases,
                global_limits,
            },
        }
    }

    pub(crate) fn encode_into(&self, dst: &mut Vec<u8>) {
        match self {
            Self::SingleSlot {
                slot,
                pos0,
                global_base,
                global_limit,
            } => {
                dst.push(0u8);
                write_u32(dst, *slot as u32);
                write_u32(dst, *pos0 as u32);
                write_u32(dst, *global_base as u32);
                write_u32(dst, *global_limit as u32);
            }
            Self::BatchedSlots {
                slots,
                positions,
                global_bases,
                global_limits,
            } => {
                dst.push(1u8);
                write_u32(dst, slots.len() as u32);
                for i in 0..slots.len() {
                    write_u32(dst, slots[i] as u32);
                    write_u32(dst, positions[i] as u32);
                    write_u32(dst, global_bases[i] as u32);
                    write_u32(dst, global_limits[i] as u32);
                }
            }
        }
    }

    pub(crate) fn decode_from(r: &mut ByteReader<'_>) -> Result<Self> {
        let tag = r.read_u8()?;
        match tag {
            0 => Ok(Self::SingleSlot {
                slot: r.read_u32()? as usize,
                pos0: r.read_u32()? as usize,
                global_base: r.read_u32()? as usize,
                global_limit: r.read_u32()? as usize,
            }),
            1 => {
                let n = r.read_u32()? as usize;
                let mut slots = Vec::with_capacity(n);
                let mut positions = Vec::with_capacity(n);
                let mut global_bases = Vec::with_capacity(n);
                let mut global_limits = Vec::with_capacity(n);
                for _ in 0..n {
                    slots.push(r.read_u32()? as usize);
                    positions.push(r.read_u32()? as usize);
                    global_bases.push(r.read_u32()? as usize);
                    global_limits.push(r.read_u32()? as usize);
                }
                Ok(Self::BatchedSlots {
                    slots,
                    positions,
                    global_bases,
                    global_limits,
                })
            }
            other => bail!("invalid OwnedKvAddressing tag {other}"),
        }
    }
}

/// Wire encoding format for inter-stage hidden activations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ActivationWireFormat {
    /// Lossless raw packed BF16 (`n_toks * hidden * 2` bytes).
    Bf16 = 0,
    /// Per-row absmax-scaled OCP FP8 E4M3FN (`n_toks * 4 + n_toks * hidden` bytes).
    Fp8E4m3 = 1,
}

impl ActivationWireFormat {
    pub(crate) fn from_u8(v: u8) -> Result<Self> {
        match v {
            0 => Ok(Self::Bf16),
            1 => Ok(Self::Fp8E4m3),
            other => bail!("invalid ActivationWireFormat tag {other}"),
        }
    }
}

/// Converts an `f32` value to OCP FP8 E4M3FN (`±448.0` max normal, round-to-nearest-even,
/// no infinities, `0x7F` for `NaN`).
#[inline]
#[must_use]
pub fn f32_to_fp8_e4m3(v: f32) -> u8 {
    if v.is_nan() {
        return 0x7F;
    }
    let bits = v.to_bits();
    let sign = ((bits >> 24) & 0x80) as u8;
    let abs_v = v.abs();
    if abs_v >= 448.0_f32 {
        return sign | 0x7E;
    }
    // Smallest normal is 2^-6 = 0.015625; smallest subnormal is 2^-9 = 1/512.
    if abs_v < 0.015_625_f32 {
        #[expect(
            clippy::cast_sign_loss,
            reason = "abs_v >= 0.0 so (abs_v * 512.0).round_ties_even() is in 0.0..=8.0"
        )]
        let m = (abs_v * 512.0_f32).round_ties_even() as u8;
        if m == 0 {
            return sign;
        }
        if m >= 8 {
            return sign | 0x08;
        }
        return sign | m;
    }
    let f32_exp = ((bits >> 23) & 0xFF).cast_signed();
    let f32_mant = bits & 0x007F_FFFF;
    let mut e4 = f32_exp - 127 + 7;
    let mut m3 = f32_mant >> 20;
    let rem = f32_mant & 0x000F_FFFF;
    if rem > 0x0008_0000 || (rem == 0x0008_0000 && (m3 & 1) == 1) {
        m3 += 1;
        if m3 == 8 {
            m3 = 0;
            e4 += 1;
        }
    }
    if e4 > 15 || (e4 == 15 && m3 >= 7) {
        return sign | 0x7E;
    }
    #[expect(
        clippy::cast_sign_loss,
        reason = "normal range guarantees e4 is in 1..=15"
    )]
    let e4_u8 = e4 as u8;
    sign | (e4_u8 << 3) | (m3 as u8)
}

/// Quantizes `n_toks` row-major BF16 activation rows (`n_toks * hidden * 2` bytes) into per-row
/// absmax-scaled OCP FP8 E4M3FN (`[scales: n_toks * f32 LE][fp8_data: n_toks * hidden u8]`).
pub fn quantize_bf16_to_fp8_e4m3_rows(
    bf16_bytes: &[u8],
    n_toks: usize,
    hidden: usize,
) -> Result<Vec<u8>> {
    let expected = n_toks * hidden * 2;
    ensure!(
        bf16_bytes.len() == expected,
        "quantize_bf16_to_fp8_e4m3_rows input len {} != expected {expected}",
        bf16_bytes.len()
    );
    let scales_bytes = n_toks * 4;
    let mut out = vec![0u8; scales_bytes + n_toks * hidden];
    let (scale_dst, data_dst) = out.split_at_mut(scales_bytes);
    let row_bf16_bytes = hidden * 2;

    for r in 0..n_toks {
        let row_src = &bf16_bytes[r * row_bf16_bytes..(r + 1) * row_bf16_bytes];
        let mut absmax = 0.0_f32;
        for ch in row_src.as_chunks::<2>().0 {
            let v = bf16_to_f32(u16::from_le_bytes(*ch)).abs();
            if v > absmax {
                absmax = v;
            }
        }
        let scale = if absmax > 0.0 {
            absmax / 448.0_f32
        } else {
            1.0_f32
        };
        let inv_scale = 1.0_f32 / scale;
        scale_dst[r * 4..(r + 1) * 4].copy_from_slice(&scale.to_le_bytes());
        let row_dst = &mut data_dst[r * hidden..(r + 1) * hidden];
        for (dst_byte, ch) in row_dst.iter_mut().zip(row_src.as_chunks::<2>().0) {
            let v = bf16_to_f32(u16::from_le_bytes(*ch));
            *dst_byte = f32_to_fp8_e4m3(v * inv_scale);
        }
    }
    Ok(out)
}

/// Dequantizes per-row absmax-scaled FP8 E4M3FN rows back into packed row-major BF16 bytes.
pub fn dequantize_fp8_e4m3_to_bf16_rows(
    fp8_bytes: &[u8],
    n_toks: usize,
    hidden: usize,
    dst_bf16: &mut [u8],
) -> Result<()> {
    let scales_bytes = n_toks * 4;
    let expected_in = scales_bytes + n_toks * hidden;
    let expected_out = n_toks * hidden * 2;
    ensure!(
        fp8_bytes.len() == expected_in,
        "dequantize_fp8_e4m3_to_bf16_rows input len {} != expected {expected_in}",
        fp8_bytes.len()
    );
    ensure!(
        dst_bf16.len() == expected_out,
        "dequantize_fp8_e4m3_to_bf16_rows dst len {} != expected {expected_out}",
        dst_bf16.len()
    );
    let (scale_src, data_src) = fp8_bytes.split_at(scales_bytes);
    let row_bf16_bytes = hidden * 2;

    for r in 0..n_toks {
        let scale = f32::from_le_bytes(scale_src[r * 4..(r + 1) * 4].try_into().expect("4 bytes"));
        let row_src = &data_src[r * hidden..(r + 1) * hidden];
        let row_dst = &mut dst_bf16[r * row_bf16_bytes..(r + 1) * row_bf16_bytes];
        for (&q, ch) in row_src.iter().zip(row_dst.as_chunks_mut::<2>().0) {
            let v = FP8_E4M3_LUT[usize::from(q)] * scale;
            *ch = f32_to_bf16(v).to_le_bytes();
        }
    }
    Ok(())
}

/// Metadata exchanged between coordinator and stage worker during initialization.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StageHandshake {
    /// Contiguous layer range owned by this stage.
    pub stage: StageRange,
    /// Backend identifier (e.g. `"generic_decoder_cuda"`).
    pub backend_name: String,
    /// Device marketing name (e.g. `"NVIDIA GeForce RTX 5090"`).
    pub device_name: String,
    /// Architecture name from `DecoderArchSpec::arch_name`.
    pub arch_name: String,
    /// Model hidden dimension.
    pub hidden: usize,
    /// Model vocabulary size.
    pub vocab: usize,
    /// Total weight bytes resident on this stage.
    pub total_weight_bytes: usize,
    /// Maximum concurrent batch size supported by this stage.
    pub max_batch_limit: usize,
    /// Effective global KV cache precision on this stage.
    pub kv_mode: DecoderKvMode,
    /// Whether this stage has SWA or Mamba-2 stateful layers requiring prefix snapshots.
    pub has_snapshots: bool,
}

impl StageHandshake {
    fn from_backend<B: DecoderBackend>(backend: &B) -> Self {
        let spec = backend.arch_spec();
        let (swa_layers, swa_slot_bytes) = backend.swa_snapshot_layout(0);
        let has_snapshots = (swa_layers > 0 && swa_slot_bytes > 0)
            || !backend.mamba_snapshot_layout(0).is_empty()
            || backend.has_remote_snapshots();
        Self {
            stage: backend.stage_range(),
            backend_name: backend.backend_name().to_owned(),
            device_name: backend.device_name(),
            arch_name: spec.arch_name.clone(),
            hidden: spec.hidden,
            vocab: spec.vocab,
            total_weight_bytes: backend.total_weight_bytes(),
            max_batch_limit: backend.max_batch_limit(),
            kv_mode: backend.kv_mode(),
            has_snapshots,
        }
    }

    pub(crate) fn encode_into(&self, dst: &mut Vec<u8>) {
        write_u32(dst, self.stage.start_layer as u32);
        write_u32(dst, self.stage.end_layer as u32);
        write_u32(dst, self.stage.total_layers as u32);
        dst.push(u8::from(self.stage.has_embed));
        dst.push(u8::from(self.stage.has_lm_head));
        write_str(dst, &self.backend_name);
        write_str(dst, &self.device_name);
        write_str(dst, &self.arch_name);
        write_u32(dst, self.hidden as u32);
        write_u32(dst, self.vocab as u32);
        write_u64(dst, self.total_weight_bytes as u64);
        write_u32(dst, self.max_batch_limit as u32);
        dst.push(match self.kv_mode {
            DecoderKvMode::Bf16 => 0,
            DecoderKvMode::Nvfp4 => 1,
        });
        dst.push(u8::from(self.has_snapshots));
    }

    pub(crate) fn decode_from(r: &mut ByteReader<'_>) -> Result<Self> {
        let stage = StageRange {
            start_layer: r.read_u32()? as usize,
            end_layer: r.read_u32()? as usize,
            total_layers: r.read_u32()? as usize,
            has_embed: r.read_u8()? != 0,
            has_lm_head: r.read_u8()? != 0,
        };
        let backend_name = r.read_str()?;
        let device_name = r.read_str()?;
        let arch_name = r.read_str()?;
        let hidden = r.read_u32()? as usize;
        let vocab = r.read_u32()? as usize;
        let total_weight_bytes = r.read_u64()? as usize;
        let max_batch_limit = r.read_u32()? as usize;
        let kv_mode = match r.read_u8()? {
            0 => DecoderKvMode::Bf16,
            1 => DecoderKvMode::Nvfp4,
            other => bail!("invalid DecoderKvMode tag {other}"),
        };
        let has_snapshots = r.read_u8()? != 0;
        Ok(Self {
            stage,
            backend_name,
            device_name,
            arch_name,
            hidden,
            vocab,
            total_weight_bytes,
            max_batch_limit,
            kv_mode,
            has_snapshots,
        })
    }
}

/// Owned input payload delivered to a pipeline stage for one forward chunk.
#[derive(Debug, Clone)]
pub enum StageForwardInput {
    /// Input token IDs (sent to stage 0).
    Tokens(Vec<u32>),
    /// Inter-stage hidden activations encoded according to `format`.
    Hidden {
        format: ActivationWireFormat,
        data: Vec<u8>,
    },
}

/// Owned output payload produced by a pipeline stage after one forward chunk.
#[derive(Debug, Clone)]
pub enum StageForwardOutput {
    /// Intermediate stage output hidden activations for the next stage.
    Hidden {
        format: ActivationWireFormat,
        data: Vec<u8>,
    },
    /// Tail stage full FP32 logits (`rows * vocab`).
    LogitsF32(Vec<f32>),
    /// Tail stage compact argmax token IDs (`rows`, 4 bytes per row).
    ArgmaxU32(Vec<u32>),
    /// Tail stage completion marker when `compute_logits == false`.
    Done,
}

/// Ticket representing an in-flight [`StageTransport::submit_forward_chunk`] RPC.
///
/// Asynchronous transports (such as [`LocalChannelTransport`]) enqueue work onto their background
/// worker thread and return immediately so upstream and downstream stages can overlap microbatched
/// prefill chunks. Synchronous transports return an already-resolved ticket via [`Self::ready`].
pub struct PendingStageForward {
    inner: PendingStageForwardInner,
}

enum PendingStageForwardInner {
    Ready(Result<StageForwardOutput>),
    Channel(mpsc::Receiver<Result<StageForwardOutput>>),
}

impl PendingStageForward {
    /// Wraps an already-completed forward result.
    #[must_use]
    pub const fn ready(result: Result<StageForwardOutput>) -> Self {
        Self {
            inner: PendingStageForwardInner::Ready(result),
        }
    }

    /// Wraps a one-shot receiver fed by a background stage worker thread.
    #[must_use]
    pub const fn from_receiver(rx: mpsc::Receiver<Result<StageForwardOutput>>) -> Self {
        Self {
            inner: PendingStageForwardInner::Channel(rx),
        }
    }

    /// Blocks until the stage completes the submitted chunk and returns its output.
    pub fn wait(self) -> Result<StageForwardOutput> {
        match self.inner {
            PendingStageForwardInner::Ready(res) => res,
            PendingStageForwardInner::Channel(rx) => rx
                .recv()
                .map_err(|_| anyhow!("local pipeline stage worker dropped reply"))?,
        }
    }
}

/// Transport abstraction connecting the pipeline coordinator to one local or remote stage worker.
pub trait StageTransport: Send {
    /// Stage metadata obtained during worker startup / handshake.
    fn handshake(&self) -> &StageHandshake;

    /// Executes one forward chunk on this stage.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors DecoderBackend::forward_hidden_chunk RPC parameters"
    )]
    fn forward_chunk(
        &mut self,
        input: StageForwardInput,
        n_toks: usize,
        kv_mode: &OwnedKvAddressing,
        compute_logits: bool,
        all_rows_logits: bool,
        run_argmax: bool,
        output_format: ActivationWireFormat,
    ) -> Result<StageForwardOutput>;

    /// Submits one forward chunk and returns a [`PendingStageForward`] completion ticket.
    ///
    /// Transports with an asynchronous background worker override this to enqueue the chunk
    /// without blocking so multiple pipeline stages can execute consecutive prefill chunks
    /// concurrently. The default implementation executes synchronously via [`Self::forward_chunk`].
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors StageTransport::forward_chunk RPC parameters"
    )]
    fn submit_forward_chunk(
        &mut self,
        input: StageForwardInput,
        n_toks: usize,
        kv_mode: &OwnedKvAddressing,
        compute_logits: bool,
        all_rows_logits: bool,
        run_argmax: bool,
        output_format: ActivationWireFormat,
    ) -> Result<PendingStageForward> {
        Ok(PendingStageForward::ready(self.forward_chunk(
            input,
            n_toks,
            kv_mode,
            compute_logits,
            all_rows_logits,
            run_argmax,
            output_format,
        )))
    }

    /// Returns `true` when [`Self::submit_forward_chunk`] enqueues onto a background worker
    /// thread without blocking on execution.
    fn supports_async_pipeline(&self) -> bool {
        false
    }

    /// Resets per-slot KV / recurrent states and drops any cached snapshots for `slot`.
    fn reset_slot(&mut self, slot: usize) -> Result<()>;

    /// Captures this stage's SWA / Mamba-2 states for `slot` under `snap_id`.
    fn save_snapshot(&mut self, slot: usize, snap_id: u64) -> Result<()>;

    /// Restores a previously captured snapshot `snap_id` for `slot`.
    fn restore_snapshot(&mut self, slot: usize, snap_id: u64) -> Result<()>;

    /// Evicts a previously captured snapshot `snap_id` for `slot`.
    fn evict_snapshot(&mut self, slot: usize, snap_id: u64) -> Result<()>;

    /// Cleanly terminates the worker thread or remote connection.
    fn shutdown(&mut self) -> Result<()>;
}

// ============================================================================
// Shared Stage Worker State Machine (used by both LocalChannel & TCP workers)
// ============================================================================

pub(crate) struct StageWorkerState<B: DecoderBackend> {
    pub(crate) backend: B,
    pub(crate) handshake: StageHandshake,
    pub(crate) snapshots: HashMap<(usize, u64), SwaPrefixSnapshot>,
    pub(crate) touched_slots: HashSet<usize>,
    pub(crate) hidden_scratch: Vec<u8>,
}

impl<B: DecoderBackend> StageWorkerState<B> {
    pub(crate) fn new(backend: B) -> Self {
        let handshake = StageHandshake::from_backend(&backend);
        Self {
            backend,
            handshake,
            snapshots: HashMap::new(),
            touched_slots: HashSet::new(),
            hidden_scratch: Vec::new(),
        }
    }

    pub(crate) fn record_touched_slots(&mut self, kv_mode: &OwnedKvAddressing) {
        match kv_mode {
            OwnedKvAddressing::SingleSlot { slot, .. } => {
                self.touched_slots.insert(*slot);
            }
            OwnedKvAddressing::BatchedSlots { slots, .. } => {
                self.touched_slots.extend(slots.iter().copied());
            }
        }
    }

    pub(crate) fn reset_all_sessions(&mut self) {
        let slots: Vec<usize> = self.touched_slots.drain().collect();
        self.snapshots.clear();
        for slot in slots {
            self.backend.on_slot_reset(slot);
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "executes one full stage forward RPC"
    )]
    pub(crate) fn handle_forward(
        &mut self,
        input: StageForwardInput,
        n_toks: usize,
        kv_mode: &OwnedKvAddressing,
        compute_logits: bool,
        all_rows_logits: bool,
        run_argmax: bool,
        output_format: ActivationWireFormat,
    ) -> Result<StageForwardOutput> {
        let h = self.handshake.hidden;
        let bf16_bytes = n_toks * h * 2;
        self.record_touched_slots(kv_mode);
        let borrowed_kv = kv_mode.as_borrowed();

        match input {
            StageForwardInput::Tokens(tokens) => {
                self.backend.forward_hidden_chunk(
                    StageInput::Tokens(&tokens),
                    n_toks,
                    borrowed_kv,
                    compute_logits,
                    all_rows_logits,
                    run_argmax,
                )?;
            }
            StageForwardInput::Hidden {
                format: ActivationWireFormat::Bf16,
                data,
            } => {
                self.backend.forward_hidden_chunk(
                    StageInput::HiddenBf16(&data),
                    n_toks,
                    borrowed_kv,
                    compute_logits,
                    all_rows_logits,
                    run_argmax,
                )?;
            }
            StageForwardInput::Hidden {
                format: ActivationWireFormat::Fp8E4m3,
                data,
            } => {
                if self.hidden_scratch.len() < bf16_bytes {
                    self.hidden_scratch.resize(bf16_bytes, 0);
                }
                dequantize_fp8_e4m3_to_bf16_rows(
                    &data,
                    n_toks,
                    h,
                    &mut self.hidden_scratch[..bf16_bytes],
                )?;
                self.backend.forward_hidden_chunk(
                    StageInput::HiddenBf16(&self.hidden_scratch[..bf16_bytes]),
                    n_toks,
                    borrowed_kv,
                    compute_logits,
                    all_rows_logits,
                    run_argmax,
                )?;
            }
        }

        if self.handshake.stage.has_lm_head {
            if !compute_logits {
                return Ok(StageForwardOutput::Done);
            }
            let rows = if all_rows_logits { n_toks } else { 1 };
            if run_argmax {
                return Ok(StageForwardOutput::ArgmaxU32(
                    self.backend.read_argmax(rows)?,
                ));
            }
            return Ok(StageForwardOutput::LogitsF32(
                self.backend.read_logits(rows)?,
            ));
        }

        if self.hidden_scratch.len() < bf16_bytes {
            self.hidden_scratch.resize(bf16_bytes, 0);
        }
        self.backend
            .read_hidden_bf16(n_toks, &mut self.hidden_scratch[..bf16_bytes])?;
        match output_format {
            ActivationWireFormat::Bf16 => Ok(StageForwardOutput::Hidden {
                format: ActivationWireFormat::Bf16,
                data: self.hidden_scratch[..bf16_bytes].to_vec(),
            }),
            ActivationWireFormat::Fp8E4m3 => {
                let data =
                    quantize_bf16_to_fp8_e4m3_rows(&self.hidden_scratch[..bf16_bytes], n_toks, h)?;
                Ok(StageForwardOutput::Hidden {
                    format: ActivationWireFormat::Fp8E4m3,
                    data,
                })
            }
        }
    }

    /// Executes a stage forward pass when hidden input bytes are already resident in a
    /// borrowed buffer (such as a registered RDMA RX memory region), avoiding an extra copy.
    #[expect(
        clippy::too_many_arguments,
        reason = "executes one full stage forward RPC with borrowed RDMA input"
    )]
    pub(crate) fn handle_forward_borrowed_hidden(
        &mut self,
        format: ActivationWireFormat,
        data: &[u8],
        n_toks: usize,
        kv_mode: &OwnedKvAddressing,
        compute_logits: bool,
        all_rows_logits: bool,
        run_argmax: bool,
    ) -> Result<()> {
        let h = self.handshake.hidden;
        let bf16_bytes = n_toks * h * 2;
        self.record_touched_slots(kv_mode);
        let borrowed_kv = kv_mode.as_borrowed();
        match format {
            ActivationWireFormat::Bf16 => self.backend.forward_hidden_chunk(
                StageInput::HiddenBf16(data),
                n_toks,
                borrowed_kv,
                compute_logits,
                all_rows_logits,
                run_argmax,
            ),
            ActivationWireFormat::Fp8E4m3 => {
                if self.hidden_scratch.len() < bf16_bytes {
                    self.hidden_scratch.resize(bf16_bytes, 0);
                }
                dequantize_fp8_e4m3_to_bf16_rows(
                    data,
                    n_toks,
                    h,
                    &mut self.hidden_scratch[..bf16_bytes],
                )?;
                self.backend.forward_hidden_chunk(
                    StageInput::HiddenBf16(&self.hidden_scratch[..bf16_bytes]),
                    n_toks,
                    borrowed_kv,
                    compute_logits,
                    all_rows_logits,
                    run_argmax,
                )
            }
        }
    }

    pub(crate) fn handle_reset_slot(&mut self, slot: usize) {
        self.snapshots.retain(|&(s, _), _| s != slot);
        self.touched_slots.remove(&slot);
        self.backend.on_slot_reset(slot);
    }

    pub(crate) fn handle_save_snapshot(&mut self, slot: usize, snap_id: u64) -> Result<()> {
        let (swa_layers, swa_slot_bytes) = self.backend.swa_snapshot_layout(slot);
        let mamba_bytes = self.backend.mamba_snapshot_layout(slot);
        if (swa_layers == 0 || swa_slot_bytes == 0) && mamba_bytes.is_empty() {
            return Ok(());
        }
        let mut swa_k = Vec::with_capacity(swa_layers);
        let mut swa_v = Vec::with_capacity(swa_layers);
        for _ in 0..swa_layers {
            swa_k.push(vec![0u8; swa_slot_bytes]);
            swa_v.push(vec![0u8; swa_slot_bytes]);
        }
        let mut mamba_conv = Vec::with_capacity(mamba_bytes.len());
        let mut mamba_ssm = Vec::with_capacity(mamba_bytes.len());
        for &(c_b, s_b) in &mamba_bytes {
            mamba_conv.push(vec![0u8; c_b]);
            mamba_ssm.push(vec![0u8; s_b]);
        }
        let mut snap = SwaPrefixSnapshot {
            tokens: Vec::new(),
            swa_k,
            swa_v,
            mamba_conv,
            mamba_ssm,
            dflash_k: Vec::new(),
            dflash_v: Vec::new(),
            remote_snap_id: snap_id,
        };
        self.backend.copy_swa_snapshot_to_host(slot, &mut snap)?;
        self.snapshots.insert((slot, snap_id), snap);
        Ok(())
    }

    pub(crate) fn handle_restore_snapshot(&mut self, slot: usize, snap_id: u64) -> Result<()> {
        let (swa_layers, swa_slot_bytes) = self.backend.swa_snapshot_layout(slot);
        let mamba_bytes = self.backend.mamba_snapshot_layout(slot);
        if (swa_layers == 0 || swa_slot_bytes == 0) && mamba_bytes.is_empty() {
            return Ok(());
        }
        let snap = self.snapshots.get(&(slot, snap_id)).with_context(|| {
            format!(
                "missing remote snapshot (slot={slot}, snap_id={snap_id}) on stage {}..{}",
                self.handshake.stage.start_layer, self.handshake.stage.end_layer
            )
        })?;
        self.backend.restore_swa_snapshot_from_host(slot, snap)
    }

    pub(crate) fn handle_evict_snapshot(&mut self, slot: usize, snap_id: u64) {
        self.snapshots.remove(&(slot, snap_id));
        self.backend.on_snapshot_evicted(slot, snap_id);
    }
}

// ============================================================================
// LocalChannelTransport (same-process dedicated worker thread per stage)
// ============================================================================

enum LocalRpc {
    Forward {
        input: StageForwardInput,
        n_toks: usize,
        kv_mode: OwnedKvAddressing,
        compute_logits: bool,
        all_rows_logits: bool,
        run_argmax: bool,
        output_format: ActivationWireFormat,
        reply: SyncSender<Result<StageForwardOutput>>,
    },
    ResetSlot {
        slot: usize,
        reply: SyncSender<Result<()>>,
    },
    SaveSnapshot {
        slot: usize,
        snap_id: u64,
        reply: SyncSender<Result<()>>,
    },
    RestoreSnapshot {
        slot: usize,
        snap_id: u64,
        reply: SyncSender<Result<()>>,
    },
    EvictSnapshot {
        slot: usize,
        snap_id: u64,
        reply: SyncSender<Result<()>>,
    },
    Shutdown {
        reply: SyncSender<Result<()>>,
    },
}

/// Handle to a [`LocalChannelTransport`] worker thread that is still loading its stage weights.
pub struct PendingLocalStage {
    name: String,
    req_tx: SyncSender<LocalRpc>,
    init_rx: mpsc::Receiver<Result<StageHandshake>>,
    join: Option<JoinHandle<()>>,
    default_wire_fmt: ActivationWireFormat,
}

impl PendingLocalStage {
    /// Waits for the worker thread to finish loading its stage and returns the connected
    /// [`LocalChannelTransport`].
    pub fn wait_ready(mut self) -> Result<LocalChannelTransport> {
        let handshake = match self.init_rx.recv() {
            Ok(Ok(hs)) => hs,
            Ok(Err(e)) => {
                if let Some(j) = self.join.take() {
                    let _ = j.join();
                }
                return Err(e.context(format!("loading local pipeline stage `{}`", self.name)));
            }
            Err(_) => {
                if let Some(j) = self.join.take() {
                    let _ = j.join();
                }
                bail!(
                    "local pipeline stage `{}` exited before completing handshake",
                    self.name
                );
            }
        };
        Ok(LocalChannelTransport {
            handshake,
            req_tx: Some(self.req_tx),
            join: self.join,
            default_wire_fmt: self.default_wire_fmt,
        })
    }
}

/// Same-node in-process stage transport backed by a dedicated OS thread and bounded channels.
///
/// The stage's [`DecoderBackend`] is constructed *inside* the worker thread so thread-local GPU
/// contexts (such as CUDA per-GPU contexts) remain pinned to the worker thread for its lifetime.
pub struct LocalChannelTransport {
    handshake: StageHandshake,
    req_tx: Option<SyncSender<LocalRpc>>,
    join: Option<JoinHandle<()>>,
    default_wire_fmt: ActivationWireFormat,
}

/// Bounded queue depth for in-flight RPCs on each [`LocalChannelTransport`] worker thread.
const LOCAL_RPC_QUEUE_DEPTH: usize = 8;

impl LocalChannelTransport {
    /// Spawns a dedicated OS thread that constructs backend `B` via `loader_fn` and immediately
    /// returns a [`PendingLocalStage`] handle so multiple GPUs can load weights concurrently.
    pub fn spawn_async<F, B>(
        name: impl Into<String>,
        loader_fn: F,
        default_wire_fmt: ActivationWireFormat,
    ) -> Result<PendingLocalStage>
    where
        F: FnOnce() -> Result<B> + Send + 'static,
        B: DecoderBackend + 'static,
    {
        let name = name.into();
        let (req_tx, req_rx) = mpsc::sync_channel::<LocalRpc>(LOCAL_RPC_QUEUE_DEPTH);
        let (init_tx, init_rx) = mpsc::sync_channel::<Result<StageHandshake>>(1);
        let thread_name = format!("siphon-pp-{name}");

        let join = thread::Builder::new()
            .name(thread_name)
            .spawn(move || {
                let backend = match loader_fn() {
                    Ok(b) => b,
                    Err(e) => {
                        let _ = init_tx.send(Err(e));
                        return;
                    }
                };
                let mut state = StageWorkerState::new(backend);
                if init_tx.send(Ok(state.handshake.clone())).is_err() {
                    return;
                }
                while let Ok(req) = req_rx.recv() {
                    match req {
                        LocalRpc::Forward {
                            input,
                            n_toks,
                            kv_mode,
                            compute_logits,
                            all_rows_logits,
                            run_argmax,
                            output_format,
                            reply,
                        } => {
                            let res = state.handle_forward(
                                input,
                                n_toks,
                                &kv_mode,
                                compute_logits,
                                all_rows_logits,
                                run_argmax,
                                output_format,
                            );
                            let _ = reply.send(res);
                        }
                        LocalRpc::ResetSlot { slot, reply } => {
                            state.handle_reset_slot(slot);
                            let _ = reply.send(Ok(()));
                        }
                        LocalRpc::SaveSnapshot {
                            slot,
                            snap_id,
                            reply,
                        } => {
                            let _ = reply.send(state.handle_save_snapshot(slot, snap_id));
                        }
                        LocalRpc::RestoreSnapshot {
                            slot,
                            snap_id,
                            reply,
                        } => {
                            let _ = reply.send(state.handle_restore_snapshot(slot, snap_id));
                        }
                        LocalRpc::EvictSnapshot {
                            slot,
                            snap_id,
                            reply,
                        } => {
                            state.handle_evict_snapshot(slot, snap_id);
                            let _ = reply.send(Ok(()));
                        }
                        LocalRpc::Shutdown { reply } => {
                            let _ = reply.send(Ok(()));
                            break;
                        }
                    }
                }
            })
            .with_context(|| format!("spawning local pipeline worker thread `{name}`"))?;

        Ok(PendingLocalStage {
            name,
            req_tx,
            init_rx,
            join: Some(join),
            default_wire_fmt,
        })
    }

    /// Spawns a dedicated OS thread that builds backend `B` via `loader_fn` and blocks until the
    /// stage completes its initial handshake.
    pub fn spawn<F, B>(
        name: impl Into<String>,
        loader_fn: F,
        default_wire_fmt: ActivationWireFormat,
    ) -> Result<Self>
    where
        F: FnOnce() -> Result<B> + Send + 'static,
        B: DecoderBackend + 'static,
    {
        Self::spawn_async(name, loader_fn, default_wire_fmt)?.wait_ready()
    }

    /// Default activation wire format configured for this transport.
    #[inline]
    #[must_use]
    pub const fn default_wire_format(&self) -> ActivationWireFormat {
        self.default_wire_fmt
    }

    fn send_unit_rpc<F>(&self, build: F) -> Result<()>
    where
        F: FnOnce(SyncSender<Result<()>>) -> LocalRpc,
    {
        let tx = self
            .req_tx
            .as_ref()
            .context("LocalChannelTransport already shut down")?;
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        tx.send(build(reply_tx))
            .map_err(|_| anyhow!("local pipeline stage worker channel closed"))?;
        reply_rx
            .recv()
            .map_err(|_| anyhow!("local pipeline stage worker dropped reply"))?
    }
}

impl StageTransport for LocalChannelTransport {
    fn handshake(&self) -> &StageHandshake {
        &self.handshake
    }

    fn forward_chunk(
        &mut self,
        input: StageForwardInput,
        n_toks: usize,
        kv_mode: &OwnedKvAddressing,
        compute_logits: bool,
        all_rows_logits: bool,
        run_argmax: bool,
        output_format: ActivationWireFormat,
    ) -> Result<StageForwardOutput> {
        self.submit_forward_chunk(
            input,
            n_toks,
            kv_mode,
            compute_logits,
            all_rows_logits,
            run_argmax,
            output_format,
        )?
        .wait()
    }

    fn submit_forward_chunk(
        &mut self,
        input: StageForwardInput,
        n_toks: usize,
        kv_mode: &OwnedKvAddressing,
        compute_logits: bool,
        all_rows_logits: bool,
        run_argmax: bool,
        output_format: ActivationWireFormat,
    ) -> Result<PendingStageForward> {
        let tx = self
            .req_tx
            .as_ref()
            .context("LocalChannelTransport already shut down")?;
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        tx.send(LocalRpc::Forward {
            input,
            n_toks,
            kv_mode: kv_mode.clone(),
            compute_logits,
            all_rows_logits,
            run_argmax,
            output_format,
            reply: reply_tx,
        })
        .map_err(|_| anyhow!("local pipeline stage worker channel closed"))?;
        Ok(PendingStageForward::from_receiver(reply_rx))
    }

    fn supports_async_pipeline(&self) -> bool {
        true
    }

    fn reset_slot(&mut self, slot: usize) -> Result<()> {
        self.send_unit_rpc(|reply| LocalRpc::ResetSlot { slot, reply })
    }

    fn save_snapshot(&mut self, slot: usize, snap_id: u64) -> Result<()> {
        self.send_unit_rpc(|reply| LocalRpc::SaveSnapshot {
            slot,
            snap_id,
            reply,
        })
    }

    fn restore_snapshot(&mut self, slot: usize, snap_id: u64) -> Result<()> {
        self.send_unit_rpc(|reply| LocalRpc::RestoreSnapshot {
            slot,
            snap_id,
            reply,
        })
    }

    fn evict_snapshot(&mut self, slot: usize, snap_id: u64) -> Result<()> {
        self.send_unit_rpc(|reply| LocalRpc::EvictSnapshot {
            slot,
            snap_id,
            reply,
        })
    }

    fn shutdown(&mut self) -> Result<()> {
        if let Some(tx) = self.req_tx.take() {
            let (reply_tx, reply_rx) = mpsc::sync_channel(1);
            let _ = tx.send(LocalRpc::Shutdown { reply: reply_tx });
            let _ = reply_rx.recv();
        }
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
        Ok(())
    }
}

impl Drop for LocalChannelTransport {
    fn drop(&mut self) {
        let _ = self.shutdown();
    }
}

// ============================================================================
// TcpStageTransport (client) & serve_tcp_stage_worker (server)
// ============================================================================

/// TCP stage transport client speaking Siphon's compact binary pipeline wire protocol
/// (`[magic: "SP"][version: 1][opcode: u8][len: u32 LE][payload]`) over `TCP_NODELAY`.
pub struct TcpStageTransport {
    stream: TcpStream,
    handshake: StageHandshake,
    frame_buf: Vec<u8>,
    shut_down: bool,
}

impl TcpStageTransport {
    /// Connects to a remote stage worker listening at `addr`, enables `TCP_NODELAY`, and
    /// performs the initial [`StageHandshake`] exchange.
    pub fn connect(addr: impl ToSocketAddrs) -> Result<Self> {
        let mut stream = TcpStream::connect(addr).context("connecting to TCP stage worker")?;
        stream
            .set_nodelay(true)
            .context("enabling TCP_NODELAY on stage transport")?;
        let mut frame_buf = Vec::with_capacity(4096);
        write_frame(&mut stream, &mut frame_buf, Opcode::Hello, &[])?;
        let resp_payload = read_ok_response(&mut stream)?;
        let mut reader = ByteReader::new(&resp_payload);
        let handshake = StageHandshake::decode_from(&mut reader)?;
        reader.ensure_eof()?;
        Ok(Self {
            stream,
            handshake,
            frame_buf,
            shut_down: false,
        })
    }

    /// Adopts an already-connected `TcpStream` that completed the initial [`Opcode::Hello`]
    /// exchange (used when `RdmaTransport::Auto` falls back cleanly to TCP without reconnecting).
    pub(crate) const fn from_connected(
        stream: TcpStream,
        handshake: StageHandshake,
        frame_buf: Vec<u8>,
    ) -> Self {
        Self {
            stream,
            handshake,
            frame_buf,
            shut_down: false,
        }
    }

    fn rpc(&mut self, opcode: Opcode, payload: &[u8]) -> Result<Vec<u8>> {
        ensure!(!self.shut_down, "TcpStageTransport already shut down");
        write_frame(&mut self.stream, &mut self.frame_buf, opcode, payload)?;
        read_ok_response(&mut self.stream)
    }
}

impl StageTransport for TcpStageTransport {
    fn handshake(&self) -> &StageHandshake {
        &self.handshake
    }

    fn forward_chunk(
        &mut self,
        input: StageForwardInput,
        n_toks: usize,
        kv_mode: &OwnedKvAddressing,
        compute_logits: bool,
        all_rows_logits: bool,
        run_argmax: bool,
        output_format: ActivationWireFormat,
    ) -> Result<StageForwardOutput> {
        let mut payload = Vec::with_capacity(64);
        write_u32(&mut payload, n_toks as u32);
        let flags = u8::from(compute_logits)
            | (u8::from(all_rows_logits) << 1)
            | (u8::from(run_argmax) << 2);
        payload.push(flags);
        payload.push(output_format as u8);
        kv_mode.encode_into(&mut payload);
        encode_forward_input(&input, &mut payload);

        let resp = self.rpc(Opcode::ForwardChunk, &payload)?;
        let mut r = ByteReader::new(&resp);
        let out = decode_forward_output(&mut r)?;
        r.ensure_eof()?;
        Ok(out)
    }

    fn reset_slot(&mut self, slot: usize) -> Result<()> {
        let mut payload = Vec::with_capacity(4);
        write_u32(&mut payload, slot as u32);
        let _ = self.rpc(Opcode::ResetSlot, &payload)?;
        Ok(())
    }

    fn save_snapshot(&mut self, slot: usize, snap_id: u64) -> Result<()> {
        let mut payload = Vec::with_capacity(12);
        write_u32(&mut payload, slot as u32);
        write_u64(&mut payload, snap_id);
        let _ = self.rpc(Opcode::SaveSnapshot, &payload)?;
        Ok(())
    }

    fn restore_snapshot(&mut self, slot: usize, snap_id: u64) -> Result<()> {
        let mut payload = Vec::with_capacity(12);
        write_u32(&mut payload, slot as u32);
        write_u64(&mut payload, snap_id);
        let _ = self.rpc(Opcode::RestoreSnapshot, &payload)?;
        Ok(())
    }

    fn evict_snapshot(&mut self, slot: usize, snap_id: u64) -> Result<()> {
        let mut payload = Vec::with_capacity(12);
        write_u32(&mut payload, slot as u32);
        write_u64(&mut payload, snap_id);
        let _ = self.rpc(Opcode::EvictSnapshot, &payload)?;
        Ok(())
    }

    fn shutdown(&mut self) -> Result<()> {
        if !self.shut_down {
            self.shut_down = true;
            let _ = write_frame(&mut self.stream, &mut self.frame_buf, Opcode::Shutdown, &[]);
            let _ = read_ok_response(&mut self.stream);
        }
        Ok(())
    }
}

impl Drop for TcpStageTransport {
    fn drop(&mut self) {
        let _ = self.shutdown();
    }
}

/// Accepts one coordinator TCP session on `listener` and serves RPCs for `backend` until the
/// coordinator sends `Shutdown` or disconnects.
#[expect(
    clippy::needless_pass_by_value,
    reason = "worker entrypoint takes ownership of the bound TcpListener for its session lifetime"
)]
pub fn serve_tcp_stage_worker<B: DecoderBackend>(listener: TcpListener, backend: B) -> Result<()> {
    let mut state = StageWorkerState::new(backend);
    let (stream, _peer) = listener
        .accept()
        .context("accepting TCP stage coordinator")?;
    let _ = serve_tcp_session(stream, &mut state)?;
    Ok(())
}

/// Accepts sequential coordinator TCP sessions on `listener` until an explicit `Shutdown` opcode
/// is received, suitable for a long-running `siphon worker` process.
#[expect(
    clippy::needless_pass_by_value,
    reason = "worker entrypoint takes ownership of the bound TcpListener for its server lifetime"
)]
pub fn serve_tcp_stage_worker_forever<B: DecoderBackend>(
    listener: TcpListener,
    backend: B,
) -> Result<()> {
    let mut state = StageWorkerState::new(backend);
    loop {
        let (stream, _peer) = listener
            .accept()
            .context("accepting TCP stage coordinator")?;
        match serve_tcp_session(stream, &mut state) {
            Ok(true) => return Ok(()),
            Ok(false) | Err(_) => {
                // Clean up all per-session snapshots and slot state on disconnect or mid-flight
                // transport error so a reconnecting coordinator never inherits stale state.
                state.reset_all_sessions();
            }
        }
    }
}

/// Returns `Ok(true)` if the client sent explicit `Opcode::Shutdown`, `Ok(false)` on clean EOF.
fn serve_tcp_session<B: DecoderBackend>(
    mut stream: TcpStream,
    state: &mut StageWorkerState<B>,
) -> Result<bool> {
    stream
        .set_nodelay(true)
        .context("enabling TCP_NODELAY on stage worker socket")?;
    let mut write_buf = Vec::with_capacity(4096);
    let mut resp_payload = Vec::with_capacity(4096);

    loop {
        let Some((opcode, payload)) = read_frame_or_eof(&mut stream)? else {
            return Ok(false);
        };
        resp_payload.clear();
        let dispatch_res: Result<bool> = match opcode {
            Opcode::Hello => {
                state.handshake.encode_into(&mut resp_payload);
                Ok(false)
            }
            Opcode::ForwardChunk => (|| -> Result<bool> {
                let mut r = ByteReader::new(&payload);
                let n_toks = r.read_u32()? as usize;
                let flags = r.read_u8()?;
                let compute_logits = (flags & 1) != 0;
                let all_rows_logits = (flags & 2) != 0;
                let run_argmax = (flags & 4) != 0;
                let output_format = ActivationWireFormat::from_u8(r.read_u8()?)?;
                let kv_mode = OwnedKvAddressing::decode_from(&mut r)?;
                let input = decode_forward_input(&mut r)?;
                r.ensure_eof()?;

                let out = state.handle_forward(
                    input,
                    n_toks,
                    &kv_mode,
                    compute_logits,
                    all_rows_logits,
                    run_argmax,
                    output_format,
                )?;
                encode_forward_output(&out, &mut resp_payload);
                Ok(false)
            })(),
            Opcode::ResetSlot => (|| -> Result<bool> {
                let mut r = ByteReader::new(&payload);
                let slot = r.read_u32()? as usize;
                r.ensure_eof()?;
                state.handle_reset_slot(slot);
                Ok(false)
            })(),
            Opcode::SaveSnapshot => (|| -> Result<bool> {
                let mut r = ByteReader::new(&payload);
                let slot = r.read_u32()? as usize;
                let snap_id = r.read_u64()?;
                r.ensure_eof()?;
                state.handle_save_snapshot(slot, snap_id)?;
                Ok(false)
            })(),
            Opcode::RestoreSnapshot => (|| -> Result<bool> {
                let mut r = ByteReader::new(&payload);
                let slot = r.read_u32()? as usize;
                let snap_id = r.read_u64()?;
                r.ensure_eof()?;
                state.handle_restore_snapshot(slot, snap_id)?;
                Ok(false)
            })(),
            Opcode::EvictSnapshot => (|| -> Result<bool> {
                let mut r = ByteReader::new(&payload);
                let slot = r.read_u32()? as usize;
                let snap_id = r.read_u64()?;
                r.ensure_eof()?;
                state.handle_evict_snapshot(slot, snap_id);
                Ok(false)
            })(),
            Opcode::Shutdown => Ok(true),
            Opcode::RdmaHandshake | Opcode::RdmaReady | Opcode::ForwardChunkRdma => Err(anyhow!(
                "RDMA transport is disabled on this TCP stage worker"
            )),
            Opcode::RespOk | Opcode::RespErr => {
                Err(anyhow!("unexpected response opcode {opcode:?} from client"))
            }
        };

        match dispatch_res {
            Ok(should_shutdown) => {
                write_frame(&mut stream, &mut write_buf, Opcode::RespOk, &resp_payload)?;
                if should_shutdown {
                    return Ok(true);
                }
            }
            Err(err) => {
                let msg = format!("{err:#}");
                write_frame(&mut stream, &mut write_buf, Opcode::RespErr, msg.as_bytes())?;
            }
        }
    }
}

// ============================================================================
// Binary Wire Codec Helpers
// ============================================================================

pub(crate) fn write_frame(
    stream: &mut TcpStream,
    frame_buf: &mut Vec<u8>,
    opcode: Opcode,
    payload: &[u8],
) -> Result<()> {
    ensure!(
        payload.len() <= MAX_FRAME_BYTES,
        "pipeline frame payload {} exceeds limit {MAX_FRAME_BYTES}",
        payload.len()
    );
    frame_buf.clear();
    frame_buf.reserve(8 + payload.len());
    frame_buf.extend_from_slice(&WIRE_MAGIC);
    frame_buf.push(WIRE_VERSION);
    frame_buf.push(opcode as u8);
    frame_buf.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    frame_buf.extend_from_slice(payload);
    stream
        .write_all(frame_buf)
        .context("writing pipeline TCP frame")
}

pub(crate) fn read_frame_or_eof(stream: &mut TcpStream) -> Result<Option<(Opcode, Vec<u8>)>> {
    let mut hdr = [0u8; 8];
    let mut got = 0usize;
    while got < 8 {
        match stream.read(&mut hdr[got..]) {
            Ok(0) => {
                if got == 0 {
                    return Ok(None);
                }
                bail!("truncated pipeline TCP frame header ({got}/8 bytes)");
            }
            Ok(n) => got += n,
            Err(e) if e.kind() == ErrorKind::Interrupted => {}
            Err(e)
                if got == 0
                    && matches!(
                        e.kind(),
                        ErrorKind::UnexpectedEof
                            | ErrorKind::ConnectionReset
                            | ErrorKind::BrokenPipe
                    ) =>
            {
                return Ok(None);
            }
            Err(e) => return Err(e).context("reading pipeline TCP frame header"),
        }
    }
    ensure!(
        hdr[0..2] == WIRE_MAGIC,
        "invalid pipeline wire magic {:?}",
        &hdr[0..2]
    );
    ensure!(
        hdr[2] == WIRE_VERSION,
        "unsupported pipeline wire version {} (expected {WIRE_VERSION})",
        hdr[2]
    );
    let opcode = Opcode::from_u8(hdr[3])?;
    let len = u32::from_le_bytes(hdr[4..8].try_into().expect("4 bytes")) as usize;
    ensure!(
        len <= MAX_FRAME_BYTES,
        "incoming pipeline frame payload {len} exceeds limit {MAX_FRAME_BYTES}"
    );
    let mut payload = vec![0u8; len];
    stream
        .read_exact(&mut payload)
        .context("reading pipeline TCP frame payload")?;
    Ok(Some((opcode, payload)))
}

pub(crate) fn read_ok_response(stream: &mut TcpStream) -> Result<Vec<u8>> {
    let Some((opcode, payload)) = read_frame_or_eof(stream)? else {
        bail!("remote pipeline stage closed connection unexpectedly");
    };
    match opcode {
        Opcode::RespOk => Ok(payload),
        Opcode::RespErr => {
            let msg = String::from_utf8_lossy(&payload);
            bail!("remote pipeline stage error: {msg}");
        }
        other => bail!("expected pipeline response opcode, got {other:?}"),
    }
}

pub(crate) fn encode_forward_input(input: &StageForwardInput, dst: &mut Vec<u8>) {
    match input {
        StageForwardInput::Tokens(toks) => {
            dst.push(0u8);
            write_u32(dst, toks.len() as u32);
            dst.reserve(toks.len() * 4);
            for &t in toks {
                dst.extend_from_slice(&t.to_le_bytes());
            }
        }
        StageForwardInput::Hidden { format, data } => {
            dst.push(1u8);
            dst.push(*format as u8);
            write_u32(dst, data.len() as u32);
            dst.extend_from_slice(data);
        }
    }
}

pub(crate) fn decode_forward_input(r: &mut ByteReader<'_>) -> Result<StageForwardInput> {
    match r.read_u8()? {
        0 => {
            let n = r.read_u32()? as usize;
            let raw = r.read_bytes(n.checked_mul(4).context("token count overflow")?)?;
            let toks = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_le_bytes(*c))
                .collect();
            Ok(StageForwardInput::Tokens(toks))
        }
        1 => {
            let format = ActivationWireFormat::from_u8(r.read_u8()?)?;
            let len = r.read_u32()? as usize;
            let data = r.read_bytes(len)?.to_vec();
            Ok(StageForwardInput::Hidden { format, data })
        }
        other => bail!("invalid StageForwardInput tag {other}"),
    }
}

pub(crate) fn encode_forward_output(out: &StageForwardOutput, dst: &mut Vec<u8>) {
    match out {
        StageForwardOutput::Hidden { format, data } => {
            dst.push(0u8);
            dst.push(*format as u8);
            write_u32(dst, data.len() as u32);
            dst.extend_from_slice(data);
        }
        StageForwardOutput::LogitsF32(logits) => {
            dst.push(1u8);
            write_u32(dst, logits.len() as u32);
            dst.reserve(logits.len() * 4);
            for &v in logits {
                dst.extend_from_slice(&v.to_le_bytes());
            }
        }
        StageForwardOutput::ArgmaxU32(ids) => {
            dst.push(2u8);
            write_u32(dst, ids.len() as u32);
            dst.reserve(ids.len() * 4);
            for &id in ids {
                dst.extend_from_slice(&id.to_le_bytes());
            }
        }
        StageForwardOutput::Done => {
            dst.push(3u8);
        }
    }
}

pub(crate) fn decode_forward_output(r: &mut ByteReader<'_>) -> Result<StageForwardOutput> {
    match r.read_u8()? {
        0 => {
            let format = ActivationWireFormat::from_u8(r.read_u8()?)?;
            let len = r.read_u32()? as usize;
            let data = r.read_bytes(len)?.to_vec();
            Ok(StageForwardOutput::Hidden { format, data })
        }
        1 => {
            let n = r.read_u32()? as usize;
            let raw = r.read_bytes(n.checked_mul(4).context("logits count overflow")?)?;
            let logits = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            Ok(StageForwardOutput::LogitsF32(logits))
        }
        2 => {
            let n = r.read_u32()? as usize;
            let raw = r.read_bytes(n.checked_mul(4).context("argmax count overflow")?)?;
            let ids = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_le_bytes(*c))
                .collect();
            Ok(StageForwardOutput::ArgmaxU32(ids))
        }
        3 => Ok(StageForwardOutput::Done),
        other => bail!("invalid StageForwardOutput tag {other}"),
    }
}

#[inline]
pub(crate) fn write_u32(dst: &mut Vec<u8>, v: u32) {
    dst.extend_from_slice(&v.to_le_bytes());
}

#[inline]
pub(crate) fn write_u64(dst: &mut Vec<u8>, v: u64) {
    dst.extend_from_slice(&v.to_le_bytes());
}

fn write_str(dst: &mut Vec<u8>, s: &str) {
    write_u32(dst, s.len() as u32);
    dst.extend_from_slice(s.as_bytes());
}

pub(crate) struct ByteReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    pub(crate) const fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    pub(crate) fn read_bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .context("pipeline wire buffer offset overflow")?;
        ensure!(
            end <= self.buf.len(),
            "unexpected EOF in pipeline wire buffer (need {n} bytes at {}, len {})",
            self.pos,
            self.buf.len()
        );
        let slice = &self.buf[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    pub(crate) fn read_u8(&mut self) -> Result<u8> {
        Ok(self.read_bytes(1)?[0])
    }

    pub(crate) fn read_u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(
            self.read_bytes(4)?.try_into().expect("4 bytes"),
        ))
    }

    pub(crate) fn read_u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(
            self.read_bytes(8)?.try_into().expect("8 bytes"),
        ))
    }

    pub(crate) fn read_str(&mut self) -> Result<String> {
        let len = self.read_u32()? as usize;
        let bytes = self.read_bytes(len)?;
        String::from_utf8(bytes.to_vec()).context("invalid UTF-8 string in pipeline wire buffer")
    }

    pub(crate) fn ensure_eof(&self) -> Result<()> {
        ensure!(
            self.pos == self.buf.len(),
            "trailing {} bytes in pipeline wire payload",
            self.buf.len() - self.pos
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fp8_e4m3_round_trips_every_finite_code_against_lut() {
        for byte in 0u8..=255 {
            if byte == 0x7F || byte == 0xFF {
                continue;
            }
            let val = FP8_E4M3_LUT[usize::from(byte)];
            let back = f32_to_fp8_e4m3(val);
            if byte == 0x80 {
                // LUT stores -0.0 or +0.0; both decode to 0.0.
                assert_eq!(FP8_E4M3_LUT[usize::from(back)], 0.0_f32);
            } else {
                assert_eq!(
                    back, byte,
                    "FP8 E4M3FN round-trip failed for 0x{byte:02X} (val={val}, got 0x{back:02X})"
                );
            }
        }
        assert_eq!(f32_to_fp8_e4m3(1000.0), 0x7E);
        assert_eq!(f32_to_fp8_e4m3(-1000.0), 0xFE);
        assert_eq!(f32_to_fp8_e4m3(f32::NAN), 0x7F);
    }

    #[test]
    fn bf16_fp8_row_quant_dequant_preserves_values_within_fp8_precision() {
        let n_toks = 3usize;
        let hidden = 64usize;
        let mut src_bf16 = Vec::with_capacity(n_toks * hidden * 2);
        let mut src_f32 = Vec::with_capacity(n_toks * hidden);
        for r in 0..n_toks {
            let row_scale = [0.25_f32, 3.5_f32, 12.0_f32][r];
            for c in 0..hidden {
                let raw = ((c as f32 - 31.5) / 31.5) * row_scale;
                let b = f32_to_bf16(raw);
                src_bf16.extend_from_slice(&b.to_le_bytes());
                src_f32.push(bf16_to_f32(b));
            }
        }
        let packed = quantize_bf16_to_fp8_e4m3_rows(&src_bf16, n_toks, hidden).unwrap();
        assert_eq!(packed.len(), n_toks * 4 + n_toks * hidden);
        let mut dst_bf16 = vec![0u8; n_toks * hidden * 2];
        dequantize_fp8_e4m3_to_bf16_rows(&packed, n_toks, hidden, &mut dst_bf16).unwrap();

        let mut max_rel = 0.0_f32;
        for (i, ch) in dst_bf16.as_chunks::<2>().0.iter().enumerate() {
            let orig = src_f32[i];
            let got = bf16_to_f32(u16::from_le_bytes(*ch));
            let err = (orig - got).abs();
            let denom = orig.abs().max(1e-2);
            max_rel = max_rel.max(err / denom);
        }
        assert!(
            max_rel < 0.08,
            "FP8 E4M3FN per-row quant/dequant relative error too high: {max_rel:.4}"
        );
    }

    #[test]
    fn handshake_and_kv_addressing_wire_round_trip() {
        let hs = StageHandshake {
            stage: StageRange {
                start_layer: 12,
                end_layer: 24,
                total_layers: 32,
                has_embed: false,
                has_lm_head: false,
            },
            backend_name: "generic_decoder_cuda".to_owned(),
            device_name: "RTX 5090".to_owned(),
            arch_name: "llama".to_owned(),
            hidden: 4096,
            vocab: 128_256,
            total_weight_bytes: 12_345_678_901,
            max_batch_limit: 16,
            kv_mode: DecoderKvMode::Nvfp4,
            has_snapshots: true,
        };
        let mut buf = Vec::new();
        hs.encode_into(&mut buf);
        let mut r = ByteReader::new(&buf);
        let decoded = StageHandshake::decode_from(&mut r).unwrap();
        r.ensure_eof().unwrap();
        assert_eq!(decoded, hs);

        for kv in [
            OwnedKvAddressing::SingleSlot {
                slot: 1,
                pos0: 42,
                global_base: 100,
                global_limit: 2048,
            },
            OwnedKvAddressing::BatchedSlots {
                slots: vec![0, 2],
                positions: vec![15, 99],
                global_bases: vec![0, 1024],
                global_limits: vec![1024, 1024],
            },
        ] {
            buf.clear();
            kv.encode_into(&mut buf);
            let mut r = ByteReader::new(&buf);
            let decoded_kv = OwnedKvAddressing::decode_from(&mut r).unwrap();
            r.ensure_eof().unwrap();
            assert_eq!(decoded_kv, kv);
        }
    }
}
