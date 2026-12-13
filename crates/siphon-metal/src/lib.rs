//! Native Apple Silicon Metal [`GraphBackend`] with runtime MSL compilation and single-function
//! JIT overrides for Siphon.
//!
//! On macOS (`aarch64` / Apple Silicon), [`MetalGraphBackend`] compiles `src/kernels.metal` at
//! runtime via `[MTLDevice newLibraryWithSource:options:error:]` (no Xcode / `xcrun metal`
//! required), allocates a single unified-memory (`MTLResourceStorageModeShared`) activation arena
//! matching [`MemoryPlan::arena_bytes`], caches weight `MTLBuffer`s across calls, and encodes the
//! entire [`ModelGraph`] into one `MTLCommandBuffer` + `MTLComputeCommandEncoder`.
//!
//! On non-macOS targets (e.g. Linux `x86_64`), this crate compiles as a clean portable stub
//! returning an informative error (`"Metal backend is only available on macOS"`).

pub mod jit;
pub mod kv;
pub mod loader;
pub mod model;
pub mod qwen4;

#[cfg(target_os = "macos")]
mod ffi;

pub use kv::KvCacheLayout;
pub use loader::{MetalLoadSummary, MetalWeightFormat};
pub use model::{MetalLoadOptions, MetalTransformerModel};
pub use qwen4::{
    MetalQwen4Model, Qwen4MetalLoadOptions, Qwen4MetalSummary, Qwen4StageTimings, Qwen27bConfig,
    dense_intermediate_size, is_dense_hybrid, qwen4_35b_a3b_config, qwen27b_config,
};

use half::f16;
use serde::{Deserialize, Serialize};

/// Block size for [`DType::Int4`](siphon::graph::DType::Int4) quantized weights.
pub const Q4_BLOCK_SIZE: usize = 32;

/// Byte size of one encoded [`Q4Block`] (`2 B` FP16 scale + `16 B` packed 4-bit nibbles = `18 B`).
pub const Q4_BLOCK_BYTES: usize = 18;

/// Group size for MLX-compatible affine 4-bit quantized weights (`Q4G64`).
pub const Q4_G64_BLOCK_SIZE: usize = 64;

/// Byte size of one encoded [`Q4G64Block`] (`4 B` FP16 scale+bias + `32 B` nibbles = `36 B`,
/// `4.5 bits/weight`).
pub const Q4_G64_BLOCK_BYTES: usize = 36;

/// Hardware capabilities queried from the active Apple Silicon / macOS Metal GPU.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MetalDeviceInfo {
    /// Device name reported by Metal (e.g. `"Apple M5 Max"`).
    pub name: String,
    /// Maximum single `MTLBuffer` allocation in bytes (`maxBufferLength`).
    pub max_buffer_length: u64,
    /// Recommended working set size in bytes (`recommendedMaxWorkingSetSize`).
    pub recommended_max_working_set_size: u64,
    /// Whether CPU and GPU share unified memory (`hasUnifiedMemory`).
    pub has_unified_memory: bool,
    /// Maximum threads per threadgroup along X (`maxThreadsPerThreadgroup.width`).
    pub max_threads_per_threadgroup: u32,
}

/// 32-element 4-bit block-quantized weight block (`4.5 bits/element`, matching `DType::Int4` and
/// `siphon_linear_q4_f32` in `src/kernels.metal`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Q4Block {
    /// IEEE 754 `f16` block scale factor bits.
    pub scale_bits: u16,
    /// Packed 4-bit unsigned nibbles (bias +8), split-half layout (`0..16` low, `16..32` high).
    pub qs: [u8; 16],
}

const _: () = assert!(std::mem::size_of::<Q4Block>() == Q4_BLOCK_BYTES);
const _: () = assert!(std::mem::align_of::<Q4Block>() == 2);

impl Q4Block {
    /// Quantizes 32 `f32` weights into a single symmetric `Q4Block` (`q in [-8, +7]`).
    #[must_use]
    pub fn quantize(values: &[f32; Q4_BLOCK_SIZE]) -> Self {
        let mut amax = 0.0_f32;
        for &v in values {
            amax = amax.max(v.abs());
        }
        let scale = if amax > 0.0 { amax / 7.0 } else { 0.0 };
        let inv_scale = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        let scale_f16 = f16::from_f32(scale);

        let mut qs = [0u8; 16];
        for (i, slot) in qs.iter_mut().enumerate() {
            let q_lo = ((values[i] * inv_scale).round().clamp(-8.0, 7.0) as i32 + 8).clamp(0, 15);
            let q_hi =
                ((values[i + 16] * inv_scale).round().clamp(-8.0, 7.0) as i32 + 8).clamp(0, 15);
            let lo = u8::try_from(q_lo).unwrap_or(0);
            let hi = u8::try_from(q_hi).unwrap_or(0);
            *slot = (lo & 0x0F) | ((hi & 0x0F) << 4);
        }

        Self {
            scale_bits: scale_f16.to_bits(),
            qs,
        }
    }

    /// Dequantizes this block back into 32 `f32` values.
    #[must_use]
    pub fn dequantize(&self) -> [f32; Q4_BLOCK_SIZE] {
        let scale = f16::from_bits(self.scale_bits).to_f32();
        let mut out = [0.0_f32; Q4_BLOCK_SIZE];
        for (i, &byte) in self.qs.iter().enumerate() {
            let lo = i32::from(byte & 0x0F) - 8;
            let hi = i32::from(byte >> 4) - 8;
            out[i] = (lo as f32) * scale;
            out[i + 16] = (hi as f32) * scale;
        }
        out
    }
}

/// Quantizes a row-major `f32` matrix `[out_features, in_features]` into packed [`Q4Block`]s.
#[must_use]
pub fn quantize_q4_matrix(
    weights: &[f32],
    out_features: usize,
    in_features: usize,
) -> Vec<Q4Block> {
    assert_eq!(weights.len(), out_features * in_features);
    assert!(
        in_features.is_multiple_of(Q4_BLOCK_SIZE),
        "in_features ({in_features}) must be divisible by {Q4_BLOCK_SIZE}"
    );
    let blocks_per_row = in_features / Q4_BLOCK_SIZE;
    let mut blocks = Vec::with_capacity(out_features * blocks_per_row);
    for row in 0..out_features {
        let src_row = &weights[row * in_features..(row + 1) * in_features];
        for b in 0..blocks_per_row {
            let arr: &[f32; Q4_BLOCK_SIZE] = src_row[b * Q4_BLOCK_SIZE..(b + 1) * Q4_BLOCK_SIZE]
                .try_into()
                .expect("chunk len 32");
            blocks.push(Q4Block::quantize(arr));
        }
    }
    blocks
}

/// Packed FP16 `(scale, bias)` metadata pair for one 64-weight affine `Q4G64` group (`4 B`,
/// matches Metal `half2`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Q4G64ScaleBias {
    /// IEEE 754 `f16` scale factor bits.
    pub scale_bits: u16,
    /// IEEE 754 `f16` additive bias (group minimum) bits.
    pub bias_bits: u16,
}

const _: () = assert!(std::mem::size_of::<Q4G64ScaleBias>() == 4);
const _: () = assert!(std::mem::align_of::<Q4G64ScaleBias>() == 2);

/// 64-element MLX-compatible affine 4-bit weight block (`w = q * scale + bias`, `q in [0, 15]`,
/// `36 bytes / 64 weights = 4.5 bits/weight`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Q4G64Block {
    /// IEEE 754 `f16` group scale factor bits.
    pub scale_bits: u16,
    /// IEEE 754 `f16` group bias/min bits.
    pub bias_bits: u16,
    /// 64 unsigned 4-bit nibbles packed LSB-first into eight `u32` words (8 weights per word).
    pub qs: [u32; 8],
}

const _: () = assert!(std::mem::size_of::<Q4G64Block>() == Q4_G64_BLOCK_BYTES);
const _: () = assert!(std::mem::align_of::<Q4G64Block>() == 4);

impl Q4G64Block {
    /// Quantizes 64 `f32` weights into a single affine `Q4G64Block` (`w = q * scale + bias`).
    #[must_use]
    pub fn quantize(values: &[f32; Q4_G64_BLOCK_SIZE]) -> Self {
        let mut vmin = f32::INFINITY;
        let mut vmax = f32::NEG_INFINITY;
        for &v in values {
            vmin = vmin.min(v);
            vmax = vmax.max(v);
        }
        let bias_f16 = f16::from_f32(vmin);
        let bias_f32 = bias_f16.to_f32();
        let range = (vmax - bias_f32).max(0.0);
        let scale_f16 = f16::from_f32(if range > 0.0 { range / 15.0 } else { 0.0 });
        let scale_f32 = scale_f16.to_f32();
        let inv_scale = if scale_f32 > 0.0 {
            1.0 / scale_f32
        } else {
            0.0
        };

        let mut qs = [0u32; 8];
        for (w_idx, word) in qs.iter_mut().enumerate() {
            let mut packed = 0u32;
            for j in 0..8 {
                let v = values[w_idx * 8 + j];
                let q_i32 = ((v - bias_f32) * inv_scale).round().clamp(0.0, 15.0) as i32;
                let q = u32::try_from(q_i32).unwrap_or(0);
                packed |= (q & 0x0F) << (j * 4);
            }
            *word = packed;
        }

        Self {
            scale_bits: scale_f16.to_bits(),
            bias_bits: bias_f16.to_bits(),
            qs,
        }
    }

    /// Dequantizes this affine block back into 64 `f32` values.
    #[must_use]
    pub fn dequantize(&self) -> [f32; Q4_G64_BLOCK_SIZE] {
        let scale = f16::from_bits(self.scale_bits).to_f32();
        let bias = f16::from_bits(self.bias_bits).to_f32();
        let mut out = [0.0_f32; Q4_G64_BLOCK_SIZE];
        for (w_idx, &word) in self.qs.iter().enumerate() {
            for j in 0..8 {
                let q = ((word >> (j * 4)) & 0x0F) as f32;
                out[w_idx * 8 + j] = q * scale + bias;
            }
        }
        out
    }

    /// Returns the packed `(scale, bias)` pair for SOA GPU storage.
    #[must_use]
    pub const fn scale_bias(&self) -> Q4G64ScaleBias {
        Q4G64ScaleBias {
            scale_bits: self.scale_bits,
            bias_bits: self.bias_bits,
        }
    }
}

/// Split-array (SOA) `Q4G64` matrix ready for 128-byte coalesced `uint2`/`uint4` Metal loads.
#[derive(Debug, Clone)]
pub struct Q4G64Matrix {
    /// Packed 4-bit nibbles `[out_features, in_features / 8]` (`u32`, 8 weights/word).
    pub qs: Vec<u32>,
    /// Packed FP16 `(scale, bias)` metadata `[out_features, in_features / 64]`.
    pub scales_biases: Vec<Q4G64ScaleBias>,
    /// Number of output rows.
    pub out_features: usize,
    /// Number of input columns (divisible by 64).
    pub in_features: usize,
}

/// Quantizes a row-major `f32` matrix `[out_features, in_features]` into a split-array
/// [`Q4G64Matrix`].
#[must_use]
pub fn quantize_q4_g64_matrix(
    weights: &[f32],
    out_features: usize,
    in_features: usize,
) -> Q4G64Matrix {
    assert_eq!(weights.len(), out_features * in_features);
    assert!(
        in_features.is_multiple_of(Q4_G64_BLOCK_SIZE),
        "in_features ({in_features}) must be divisible by {Q4_G64_BLOCK_SIZE}"
    );
    let groups_per_row = in_features / Q4_G64_BLOCK_SIZE;
    let total_groups = out_features * groups_per_row;
    let mut qs = Vec::with_capacity(total_groups * 8);
    let mut scales_biases = Vec::with_capacity(total_groups);
    for row in 0..out_features {
        let src_row = &weights[row * in_features..(row + 1) * in_features];
        for g in 0..groups_per_row {
            let arr: &[f32; Q4_G64_BLOCK_SIZE] = src_row
                [g * Q4_G64_BLOCK_SIZE..(g + 1) * Q4_G64_BLOCK_SIZE]
                .try_into()
                .expect("chunk len 64");
            let blk = Q4G64Block::quantize(arr);
            qs.extend_from_slice(&blk.qs);
            scales_biases.push(blk.scale_bias());
        }
    }
    Q4G64Matrix {
        qs,
        scales_biases,
        out_features,
        in_features,
    }
}

/// Summary timing metrics returned by direct Metal GEMV microbenchmarks.
#[derive(Debug, Clone, Copy)]
pub struct GemvBenchStats {
    /// Mean GPU execution time per iteration in seconds.
    pub mean_secs: f64,
    /// Total bytes transferred per iteration (weights + input + output).
    pub bytes_moved: usize,
    /// Achieved effective memory bandwidth in decimal GB/s.
    pub gb_per_sec: f64,
}

#[cfg(target_os = "macos")]
mod macos_impl {
    use std::{
        collections::{BTreeMap, HashMap},
        ffi::c_void,
        path::Path,
    };

    use anyhow::{Context as _, bail, ensure};
    use siphon::graph::{
        BackendCaps, BufferKind, DType, GraphBackend, GraphInputs, GraphOutputs, MemoryPlan,
        ModelGraph, OpKind, TensorData, TensorId,
    };

    use crate::{
        GemvBenchStats, MetalDeviceInfo, Q4_BLOCK_BYTES, Q4_BLOCK_SIZE, Q4Block,
        ffi::{MetalBuffer, MetalCommandQueue, MetalDevice, MetalLibrary, MetalPipeline},
        jit::{self, LoadedOverride},
    };

    const EMBEDDED_MSL: &str = include_str!("kernels.metal");

    const KERNEL_NAMES: &[&str] = &[
        "siphon_embed_f32",
        "siphon_rmsnorm_f32",
        "siphon_fused_add_rmsnorm_f32",
        "siphon_linear_f32",
        "siphon_linear_q4_f32",
        "siphon_fused_linear_add_f32",
        "siphon_fused_gate_up_silu_f32",
        "siphon_silu_mul_f32",
        "siphon_gelu_f32",
        "siphon_add_f32",
        "siphon_mul_f32",
        "siphon_copy_f32",
        "siphon_rope_f32",
        "siphon_sdpa_f32",
        "siphon_moe_route_topk_f32",
        "siphon_moe_expert_ffn_f32",
        "siphon_lm_head_f32",
        "siphon_sample_argmax_f32",
    ];

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct EmbedParams {
        rows: u32,
        vocab_size: u32,
        hidden_size: u32,
        _pad: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct RmsNormParams {
        rows: u32,
        cols: u32,
        eps: f32,
        one_plus_weight: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct LinearParams {
        rows: u32,
        in_features: u32,
        out_features: u32,
        has_bias: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Q4LinearParams {
        rows: u32,
        in_features: u32,
        out_features: u32,
        blocks_per_row: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct GateUpParams {
        rows: u32,
        in_features: u32,
        intermediate_size: u32,
        _pad: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct ElementwiseParams {
        n: u32,
        _p0: u32,
        _p1: u32,
        _p2: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct RopeParams {
        batch: u32,
        seq_len: u32,
        num_heads: u32,
        head_dim: u32,
        rot_dim: u32,
        rope_theta: f32,
        _p0: u32,
        _p1: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SdpaParams {
        batch: u32,
        seq_len: u32,
        num_q_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        causal: u32,
        sliding_window: u32,
        _pad: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct MoeRouteParams {
        rows: u32,
        hidden_size: u32,
        num_experts: u32,
        top_k: u32,
        norm_topk_prob: u32,
        _p0: u32,
        _p1: u32,
        _p2: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct MoeFfnParams {
        rows: u32,
        num_experts: u32,
        top_k: u32,
        hidden_size: u32,
        intermediate_size: u32,
        _p0: u32,
        _p1: u32,
        _p2: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct LmHeadParams {
        rows: u32,
        hidden_size: u32,
        vocab_size: u32,
        _pad: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SampleParams {
        rows: u32,
        vocab_size: u32,
        _p0: u32,
        _p1: u32,
    }

    struct CachedWeight {
        buffer: MetalBuffer,
        fingerprint: (usize, u32, u32, u32, u32),
    }

    fn weight_fingerprint(data: &[f32]) -> (usize, u32, u32, u32, u32) {
        let len = data.len();
        if len == 0 {
            return (0, 0, 0, 0, 0);
        }
        (
            len,
            data[0].to_bits(),
            data[len / 3].to_bits(),
            data[(2 * len) / 3].to_bits(),
            data[len - 1].to_bits(),
        )
    }

    /// Native Apple Silicon Metal implementation of [`GraphBackend`].
    pub struct MetalGraphBackend {
        device: MetalDevice,
        info: MetalDeviceInfo,
        queue: MetalCommandQueue,
        _base_library: MetalLibrary,
        _override_libraries: Vec<MetalLibrary>,
        pipelines: HashMap<String, MetalPipeline>,
        active_overrides: BTreeMap<String, LoadedOverride>,
        arena: Option<MetalBuffer>,
        weight_cache: HashMap<String, CachedWeight>,
        input_buffers: HashMap<TensorId, MetalBuffer>,
        dummy_buffer: MetalBuffer,
        last_gpu_time_secs: f64,
    }

    impl MetalGraphBackend {
        /// Initializes Metal on the default Apple Silicon GPU, compiling embedded MSL kernels and
        /// applying any runtime overrides configured via `SIPHON_METAL_JIT_DIR` or
        /// `SIPHON_METAL_JIT_CACHE=1`.
        pub fn new() -> anyhow::Result<Self> {
            let env_dir = jit::resolve_override_dir_from_env();
            Self::with_jit_dir(env_dir.as_deref())
        }

        /// Initializes Metal with an explicit optional JIT override directory.
        pub fn with_jit_dir(jit_dir: Option<&Path>) -> anyhow::Result<Self> {
            let device = MetalDevice::system_default()?;
            let info = device.info()?;
            let queue = device.new_command_queue()?;
            let base_library = device.compile_library(EMBEDDED_MSL)?;

            let overrides = match jit_dir {
                Some(dir) => jit::load_overrides_from_dir(dir)?,
                None => BTreeMap::new(),
            };

            let mut override_libraries = Vec::new();
            let mut pipelines = HashMap::with_capacity(KERNEL_NAMES.len() + overrides.len());
            let mut active_overrides = BTreeMap::new();

            for &name in KERNEL_NAMES {
                if let Some(ov) = overrides.get(name) {
                    let lib = device.compile_library(&ov.source).with_context(|| {
                        format!(
                            "failed to compile Metal JIT override '{}' from {}",
                            ov.function,
                            ov.path.display()
                        )
                    })?;
                    let pso = device.new_pipeline(&lib, name)?;
                    pipelines.insert(name.to_owned(), pso);
                    override_libraries.push(lib);
                    active_overrides.insert(
                        name.to_owned(),
                        LoadedOverride {
                            function: ov.function.clone(),
                            path: ov.path.clone(),
                            sha256: ov.sha256.clone(),
                        },
                    );
                } else {
                    let pso = device.new_pipeline(&base_library, name)?;
                    pipelines.insert(name.to_owned(), pso);
                }
            }

            let dummy_buffer = device.new_shared_buffer(64)?;

            Ok(Self {
                device,
                info,
                queue,
                _base_library: base_library,
                _override_libraries: override_libraries,
                pipelines,
                active_overrides,
                arena: None,
                weight_cache: HashMap::new(),
                input_buffers: HashMap::new(),
                dummy_buffer,
                last_gpu_time_secs: 0.0,
            })
        }

        /// Hardware properties of the active Apple Silicon Metal GPU.
        #[must_use]
        pub const fn device_info(&self) -> &MetalDeviceInfo {
            &self.info
        }

        /// Active single-function `.metal` JIT overrides loaded from disk with SHA-256 digests.
        #[must_use]
        pub const fn active_overrides(&self) -> &BTreeMap<String, LoadedOverride> {
            &self.active_overrides
        }

        /// GPU execution duration (in seconds) of the most recent [`GraphBackend::execute`] call.
        #[must_use]
        pub const fn last_gpu_time_secs(&self) -> f64 {
            self.last_gpu_time_secs
        }

        /// Clears all cached GPU weight buffers.
        pub fn clear_weight_cache(&mut self) {
            self.weight_cache.clear();
        }

        /// Executes `siphon_linear_q4_f32` directly on Apple Silicon unified memory and returns the
        /// output vector `[out_features]` along with GPU duration in seconds.
        pub fn run_linear_q4_f32(
            &mut self,
            x: &[f32],
            w_q4: &[Q4Block],
            in_features: usize,
            out_features: usize,
        ) -> anyhow::Result<(Vec<f32>, f64)> {
            ensure!(
                in_features.is_multiple_of(Q4_BLOCK_SIZE),
                "in_features must be divisible by {Q4_BLOCK_SIZE}"
            );
            let blocks_per_row = in_features / Q4_BLOCK_SIZE;
            ensure!(x.len() == in_features, "x len mismatch");
            ensure!(
                w_q4.len() == out_features * blocks_per_row,
                "w_q4 len mismatch"
            );

            let mut x_buf = self.device.new_shared_buffer(in_features * 4)?;
            x_buf.write_slice(x)?;
            let mut w_buf = self.device.new_shared_buffer(w_q4.len() * Q4_BLOCK_BYTES)?;
            w_buf.write_slice(w_q4)?;
            let out_buf = self.device.new_shared_buffer(out_features * 4)?;

            let params = Q4LinearParams {
                rows: 1,
                in_features: u32::try_from(in_features)?,
                out_features: u32::try_from(out_features)?,
                blocks_per_row: u32::try_from(blocks_per_row)?,
            };
            let pso = self.pipeline("siphon_linear_q4_f32")?;
            let mut batch = self.queue.begin_batch()?;
            batch.dispatch(
                pso,
                &[
                    (x_buf.raw_handle(), 0),
                    (w_buf.raw_handle(), 0),
                    (out_buf.raw_handle(), 0),
                ],
                &params,
                (u32::try_from(out_features.div_ceil(16))?, 1, 1),
                (32, 8, 1),
            )?;
            let secs = batch.commit_and_wait()?;
            let out = out_buf.read_f32_at(0, out_features)?;
            Ok((out, secs))
        }

        /// Benchmarks `siphon_linear_f32` (`rows=1`, `[in_features] x [out_features, in_features]`)
        /// using persistent shared GPU buffers and hardware GPU timestamps.
        pub fn benchmark_linear_f32(
            &mut self,
            in_features: usize,
            out_features: usize,
            warmup: usize,
            iters: usize,
        ) -> anyhow::Result<GemvBenchStats> {
            let x: Vec<f32> = (0..in_features)
                .map(|i| ((i as f32) * 0.013).sin())
                .collect();
            let w: Vec<f32> = (0..out_features * in_features)
                .map(|i| (((i % 8191) as f32) * 0.0017 - 0.5) * 0.2)
                .collect();

            let mut x_buf = self.device.new_shared_buffer(in_features * 4)?;
            x_buf.write_slice(&x)?;
            let mut w_buf = self
                .device
                .new_shared_buffer(out_features * in_features * 4)?;
            w_buf.write_slice(&w)?;
            let out_buf = self.device.new_shared_buffer(out_features * 4)?;

            let params = LinearParams {
                rows: 1,
                in_features: u32::try_from(in_features)?,
                out_features: u32::try_from(out_features)?,
                has_bias: 0,
            };
            let pso = &self.pipelines["siphon_linear_f32"];
            let grid = (u32::try_from(out_features.div_ceil(16))?, 1, 1);

            for _ in 0..warmup {
                let mut cmd = self.queue.begin_batch()?;
                cmd.dispatch(
                    pso,
                    &[
                        (x_buf.raw_handle(), 0),
                        (w_buf.raw_handle(), 0),
                        (self.dummy_buffer.raw_handle(), 0),
                        (out_buf.raw_handle(), 0),
                    ],
                    &params,
                    grid,
                    (32, 8, 1),
                )?;
                let _ = cmd.commit_and_wait()?;
            }

            // Batch `iters` dispatches into one command buffer to measure steady-state GPU
            // memory bandwidth without per-dispatch host round-trip overhead.
            let mut cmd = self.queue.begin_batch()?;
            for _ in 0..iters {
                cmd.dispatch(
                    pso,
                    &[
                        (x_buf.raw_handle(), 0),
                        (w_buf.raw_handle(), 0),
                        (self.dummy_buffer.raw_handle(), 0),
                        (out_buf.raw_handle(), 0),
                    ],
                    &params,
                    grid,
                    (32, 8, 1),
                )?;
            }
            let total_secs = cmd.commit_and_wait()?;
            let mean_secs = total_secs / (iters.max(1) as f64);
            let bytes_moved = (out_features * in_features + in_features + out_features) * 4;
            let gb_per_sec = (bytes_moved as f64 / 1e9) / mean_secs;
            Ok(GemvBenchStats {
                mean_secs,
                bytes_moved,
                gb_per_sec,
            })
        }

        /// Benchmarks `siphon_linear_q4_f32` (`rows=1`, 4.5 bits/elem) using persistent shared
        /// GPU buffers and hardware GPU timestamps.
        pub fn benchmark_linear_q4_f32(
            &mut self,
            in_features: usize,
            out_features: usize,
            warmup: usize,
            iters: usize,
        ) -> anyhow::Result<GemvBenchStats> {
            ensure!(
                in_features.is_multiple_of(Q4_BLOCK_SIZE),
                "in_features must be divisible by {Q4_BLOCK_SIZE}"
            );
            let blocks_per_row = in_features / Q4_BLOCK_SIZE;
            let x: Vec<f32> = (0..in_features)
                .map(|i| ((i as f32) * 0.013).sin())
                .collect();
            let total_blocks = out_features * blocks_per_row;
            let mut w_q4 = Vec::with_capacity(total_blocks);
            for b in 0..total_blocks {
                let s = half::f16::from_f32(((b % 97) as f32 + 1.0) * 0.002).to_bits();
                let byte = ((b as u8).wrapping_mul(37)) ^ 0x5A;
                w_q4.push(Q4Block {
                    scale_bits: s,
                    qs: [byte; 16],
                });
            }

            let mut x_buf = self.device.new_shared_buffer(in_features * 4)?;
            x_buf.write_slice(&x)?;
            let mut w_buf = self
                .device
                .new_shared_buffer(total_blocks * Q4_BLOCK_BYTES)?;
            w_buf.write_slice(&w_q4)?;
            let out_buf = self.device.new_shared_buffer(out_features * 4)?;

            let params = Q4LinearParams {
                rows: 1,
                in_features: u32::try_from(in_features)?,
                out_features: u32::try_from(out_features)?,
                blocks_per_row: u32::try_from(blocks_per_row)?,
            };
            let pso = &self.pipelines["siphon_linear_q4_f32"];
            let grid = (u32::try_from(out_features.div_ceil(16))?, 1, 1);

            for _ in 0..warmup {
                let mut cmd = self.queue.begin_batch()?;
                cmd.dispatch(
                    pso,
                    &[
                        (x_buf.raw_handle(), 0),
                        (w_buf.raw_handle(), 0),
                        (out_buf.raw_handle(), 0),
                    ],
                    &params,
                    grid,
                    (32, 8, 1),
                )?;
                let _ = cmd.commit_and_wait()?;
            }

            let mut cmd = self.queue.begin_batch()?;
            for _ in 0..iters {
                cmd.dispatch(
                    pso,
                    &[
                        (x_buf.raw_handle(), 0),
                        (w_buf.raw_handle(), 0),
                        (out_buf.raw_handle(), 0),
                    ],
                    &params,
                    grid,
                    (32, 8, 1),
                )?;
            }
            let total_secs = cmd.commit_and_wait()?;
            let mean_secs = total_secs / (iters.max(1) as f64);
            let bytes_moved = total_blocks * Q4_BLOCK_BYTES + (in_features + out_features) * 4;
            let gb_per_sec = (bytes_moved as f64 / 1e9) / mean_secs;
            Ok(GemvBenchStats {
                mean_secs,
                bytes_moved,
                gb_per_sec,
            })
        }

        fn pipeline(&self, name: &str) -> anyhow::Result<&MetalPipeline> {
            self.pipelines
                .get(name)
                .with_context(|| format!("missing Metal compute pipeline '{name}'"))
        }

        fn ensure_arena(&mut self, arena_bytes: usize) -> anyhow::Result<()> {
            let need_alloc = self
                .arena
                .as_ref()
                .is_none_or(|b| b.byte_len() < arena_bytes);
            if need_alloc {
                self.arena = Some(self.device.new_shared_buffer(arena_bytes.max(64))?);
            }
            Ok(())
        }

        fn prepare_weights(
            &mut self,
            graph: &ModelGraph,
            inputs: &GraphInputs,
        ) -> anyhow::Result<()> {
            for desc in &graph.tensors {
                if desc.kind != BufferKind::Weight {
                    continue;
                }
                let key = desc.weight_key.as_deref().unwrap_or(&desc.name);
                let data = inputs
                    .weights
                    .get(key)
                    .or_else(|| inputs.weights.get(&desc.name))
                    .with_context(|| format!("missing weight {key:?} (tensor {})", desc.name))?;

                let fp = weight_fingerprint(data);
                let cache_hit = self
                    .weight_cache
                    .get(key)
                    .is_some_and(|c| c.fingerprint == fp);
                if !cache_hit {
                    let bytes = std::mem::size_of_val(data.as_slice());
                    let mut buf = self.device.new_shared_buffer(bytes)?;
                    buf.write_slice(data)?;
                    self.weight_cache.insert(
                        key.to_owned(),
                        CachedWeight {
                            buffer: buf,
                            fingerprint: fp,
                        },
                    );
                }
            }
            Ok(())
        }

        fn prepare_inputs(
            &mut self,
            graph: &ModelGraph,
            inputs: &GraphInputs,
        ) -> anyhow::Result<()> {
            for &in_id in &graph.inputs {
                let desc = graph.tensor(in_id);
                let payload = inputs
                    .tensors
                    .get(&in_id)
                    .with_context(|| format!("missing graph input {in_id} ({})", desc.name))?;
                let bytes = match payload {
                    TensorData::F32(v) => v.len() * 4,
                    TensorData::U32(v) => v.len() * 4,
                    TensorData::I32(v) => v.len() * 4,
                };
                let need_alloc = self
                    .input_buffers
                    .get(&in_id)
                    .is_none_or(|b| b.byte_len() < bytes);
                if need_alloc {
                    let buf = self.device.new_shared_buffer(bytes.max(16))?;
                    self.input_buffers.insert(in_id, buf);
                }
                let buf = self
                    .input_buffers
                    .get_mut(&in_id)
                    .expect("input buffer allocated");
                match payload {
                    TensorData::F32(v) => buf.write_slice(v)?,
                    TensorData::U32(v) => buf.write_slice(v)?,
                    TensorData::I32(v) => buf.write_slice(v)?,
                }
            }
            Ok(())
        }

        fn resolve_binding(
            &self,
            graph: &ModelGraph,
            plan: &MemoryPlan,
            id: TensorId,
        ) -> anyhow::Result<(*mut c_void, usize)> {
            let desc = graph.tensor(id);
            match desc.kind {
                BufferKind::Input => {
                    let buf = self
                        .input_buffers
                        .get(&id)
                        .with_context(|| format!("missing uploaded input buffer for {id}"))?;
                    Ok((buf.raw_handle(), 0))
                }
                BufferKind::Weight => {
                    let key = desc.weight_key.as_deref().unwrap_or(&desc.name);
                    let cached = self
                        .weight_cache
                        .get(key)
                        .with_context(|| format!("missing cached weight buffer {key:?}"))?;
                    Ok((cached.buffer.raw_handle(), 0))
                }
                BufferKind::Activation => {
                    let alloc = plan.arena.get(id).with_context(|| {
                        format!("activation {id} ({}) missing from arena", desc.name)
                    })?;
                    let arena = self
                        .arena
                        .as_ref()
                        .context("Metal activation arena not allocated")?;
                    Ok((arena.raw_handle(), alloc.offset))
                }
                other => bail!(
                    "unsupported Metal buffer kind {other:?} for tensor {}",
                    desc.name
                ),
            }
        }
    }

    impl GraphBackend for MetalGraphBackend {
        fn name(&self) -> &'static str {
            "metal"
        }

        fn caps(&self) -> BackendCaps {
            BackendCaps::metal()
        }

        #[expect(
            clippy::too_many_lines,
            reason = "single-command-buffer Metal dispatch across all canonical and fused graph operators"
        )]
        fn execute(
            &mut self,
            graph: &ModelGraph,
            plan: &MemoryPlan,
            inputs: &GraphInputs,
        ) -> anyhow::Result<GraphOutputs> {
            graph.validate()?;
            plan.verify_no_overlap()?;
            ensure!(
                inputs.batch == plan.batch && inputs.seq_len == plan.seq_len,
                "input dims ({}, {}) do not match memory plan ({}, {})",
                inputs.batch,
                inputs.seq_len,
                plan.batch,
                plan.seq_len
            );

            self.ensure_arena(plan.arena_bytes)?;
            self.prepare_weights(graph, inputs)?;
            self.prepare_inputs(graph, inputs)?;

            let rows = inputs.batch * inputs.seq_len;
            let rows_u32 = u32::try_from(rows)?;
            let batch_u32 = u32::try_from(inputs.batch)?;
            let seq_u32 = u32::try_from(inputs.seq_len)?;

            let mut cmd = self.queue.begin_batch()?;

            for (node_idx, node) in graph.nodes.iter().enumerate() {
                if node_idx > 0 {
                    cmd.barrier()?;
                }
                match &node.op {
                    OpKind::Embed {
                        vocab_size,
                        hidden_size,
                    } => {
                        let b_tok = self.resolve_binding(graph, plan, node.inputs[0])?;
                        let b_w = self.resolve_binding(graph, plan, node.inputs[1])?;
                        let b_out = self.resolve_binding(graph, plan, node.outputs[0])?;
                        let params = EmbedParams {
                            rows: rows_u32,
                            vocab_size: u32::try_from(*vocab_size)?,
                            hidden_size: u32::try_from(*hidden_size)?,
                            _pad: 0,
                        };
                        cmd.dispatch(
                            self.pipeline("siphon_embed_f32")?,
                            &[b_tok, b_w, b_out],
                            &params,
                            (u32::try_from(hidden_size.div_ceil(256))?, rows_u32, 1),
                            (256, 1, 1),
                        )?;
                    }

                    OpKind::RmsNorm {
                        eps,
                        one_plus_weight,
                    }
                    | OpKind::FusedRmsNormQuant {
                        eps,
                        one_plus_weight,
                        ..
                    } => {
                        let b_x = self.resolve_binding(graph, plan, node.inputs[0])?;
                        let b_w = self.resolve_binding(graph, plan, node.inputs[1])?;
                        let b_out = self.resolve_binding(graph, plan, node.outputs[0])?;
                        let cols = graph
                            .tensor(node.inputs[0])
                            .shape
                            .numel(inputs.batch, inputs.seq_len)
                            / rows;
                        let params = RmsNormParams {
                            rows: rows_u32,
                            cols: u32::try_from(cols)?,
                            eps: *eps,
                            one_plus_weight: u32::from(*one_plus_weight),
                        };
                        cmd.dispatch(
                            self.pipeline("siphon_rmsnorm_f32")?,
                            &[b_x, b_w, b_out],
                            &params,
                            (rows_u32, 1, 1),
                            (256, 1, 1),
                        )?;
                    }

                    OpKind::FusedAddRmsNorm {
                        eps,
                        one_plus_weight,
                    } => {
                        let b_lhs = self.resolve_binding(graph, plan, node.inputs[0])?;
                        let b_rhs = self.resolve_binding(graph, plan, node.inputs[1])?;
                        let b_w = self.resolve_binding(graph, plan, node.inputs[2])?;
                        let b_out = self.resolve_binding(graph, plan, node.outputs[0])?;
                        let cols = graph
                            .tensor(node.inputs[0])
                            .shape
                            .numel(inputs.batch, inputs.seq_len)
                            / rows;
                        let params = RmsNormParams {
                            rows: rows_u32,
                            cols: u32::try_from(cols)?,
                            eps: *eps,
                            one_plus_weight: u32::from(*one_plus_weight),
                        };
                        cmd.dispatch(
                            self.pipeline("siphon_fused_add_rmsnorm_f32")?,
                            &[b_lhs, b_rhs, b_w, b_out],
                            &params,
                            (rows_u32, 1, 1),
                            (256, 1, 1),
                        )?;
                    }

                    OpKind::Linear {
                        in_features,
                        out_features,
                        has_bias,
                        ..
                    } => {
                        let b_x = self.resolve_binding(graph, plan, node.inputs[0])?;
                        let b_w = self.resolve_binding(graph, plan, node.inputs[1])?;
                        let b_bias = if *has_bias {
                            self.resolve_binding(graph, plan, node.inputs[2])?
                        } else {
                            (self.dummy_buffer.raw_handle(), 0)
                        };
                        let b_out = self.resolve_binding(graph, plan, node.outputs[0])?;
                        let params = LinearParams {
                            rows: rows_u32,
                            in_features: u32::try_from(*in_features)?,
                            out_features: u32::try_from(*out_features)?,
                            has_bias: u32::from(*has_bias),
                        };
                        cmd.dispatch(
                            self.pipeline("siphon_linear_f32")?,
                            &[b_x, b_w, b_bias, b_out],
                            &params,
                            (u32::try_from(out_features.div_ceil(16))?, rows_u32, 1),
                            (32, 8, 1),
                        )?;
                    }

                    OpKind::FusedLinearAdd {
                        in_features,
                        out_features,
                        ..
                    } => {
                        let b_x = self.resolve_binding(graph, plan, node.inputs[0])?;
                        let b_w = self.resolve_binding(graph, plan, node.inputs[1])?;
                        let b_res = self.resolve_binding(graph, plan, node.inputs[2])?;
                        let b_out = self.resolve_binding(graph, plan, node.outputs[0])?;
                        let params = LinearParams {
                            rows: rows_u32,
                            in_features: u32::try_from(*in_features)?,
                            out_features: u32::try_from(*out_features)?,
                            has_bias: 0,
                        };
                        cmd.dispatch(
                            self.pipeline("siphon_fused_linear_add_f32")?,
                            &[b_x, b_w, b_res, b_out],
                            &params,
                            (u32::try_from(out_features.div_ceil(16))?, rows_u32, 1),
                            (32, 8, 1),
                        )?;
                    }

                    OpKind::FusedGateUpSilu {
                        in_features,
                        intermediate_size,
                        ..
                    } => {
                        let b_x = self.resolve_binding(graph, plan, node.inputs[0])?;
                        let b_gate_w = self.resolve_binding(graph, plan, node.inputs[1])?;
                        let b_up_w = self.resolve_binding(graph, plan, node.inputs[2])?;
                        let b_out = self.resolve_binding(graph, plan, node.outputs[0])?;
                        let params = GateUpParams {
                            rows: rows_u32,
                            in_features: u32::try_from(*in_features)?,
                            intermediate_size: u32::try_from(*intermediate_size)?,
                            _pad: 0,
                        };
                        cmd.dispatch(
                            self.pipeline("siphon_fused_gate_up_silu_f32")?,
                            &[b_x, b_gate_w, b_up_w, b_out],
                            &params,
                            (u32::try_from(intermediate_size.div_ceil(8))?, rows_u32, 1),
                            (32, 8, 1),
                        )?;
                    }

                    OpKind::SiluMul => {
                        let b_g = self.resolve_binding(graph, plan, node.inputs[0])?;
                        let b_u = self.resolve_binding(graph, plan, node.inputs[1])?;
                        let b_out = self.resolve_binding(graph, plan, node.outputs[0])?;
                        let n = graph
                            .tensor(node.outputs[0])
                            .shape
                            .numel(inputs.batch, inputs.seq_len);
                        let params = ElementwiseParams {
                            n: u32::try_from(n)?,
                            _p0: 0,
                            _p1: 0,
                            _p2: 0,
                        };
                        cmd.dispatch(
                            self.pipeline("siphon_silu_mul_f32")?,
                            &[b_g, b_u, b_out],
                            &params,
                            (u32::try_from(n.div_ceil(256))?, 1, 1),
                            (256, 1, 1),
                        )?;
                    }

                    OpKind::Gelu => {
                        let b_x = self.resolve_binding(graph, plan, node.inputs[0])?;
                        let b_out = self.resolve_binding(graph, plan, node.outputs[0])?;
                        let n = graph
                            .tensor(node.outputs[0])
                            .shape
                            .numel(inputs.batch, inputs.seq_len);
                        let params = ElementwiseParams {
                            n: u32::try_from(n)?,
                            _p0: 0,
                            _p1: 0,
                            _p2: 0,
                        };
                        cmd.dispatch(
                            self.pipeline("siphon_gelu_f32")?,
                            &[b_x, b_out],
                            &params,
                            (u32::try_from(n.div_ceil(256))?, 1, 1),
                            (256, 1, 1),
                        )?;
                    }

                    OpKind::Add => {
                        let b_a = self.resolve_binding(graph, plan, node.inputs[0])?;
                        let b_b = self.resolve_binding(graph, plan, node.inputs[1])?;
                        let b_out = self.resolve_binding(graph, plan, node.outputs[0])?;
                        let n = graph
                            .tensor(node.outputs[0])
                            .shape
                            .numel(inputs.batch, inputs.seq_len);
                        let params = ElementwiseParams {
                            n: u32::try_from(n)?,
                            _p0: 0,
                            _p1: 0,
                            _p2: 0,
                        };
                        cmd.dispatch(
                            self.pipeline("siphon_add_f32")?,
                            &[b_a, b_b, b_out],
                            &params,
                            (u32::try_from(n.div_ceil(256))?, 1, 1),
                            (256, 1, 1),
                        )?;
                    }

                    OpKind::Mul => {
                        let b_a = self.resolve_binding(graph, plan, node.inputs[0])?;
                        let b_b = self.resolve_binding(graph, plan, node.inputs[1])?;
                        let b_out = self.resolve_binding(graph, plan, node.outputs[0])?;
                        let n = graph
                            .tensor(node.outputs[0])
                            .shape
                            .numel(inputs.batch, inputs.seq_len);
                        let params = ElementwiseParams {
                            n: u32::try_from(n)?,
                            _p0: 0,
                            _p1: 0,
                            _p2: 0,
                        };
                        cmd.dispatch(
                            self.pipeline("siphon_mul_f32")?,
                            &[b_a, b_b, b_out],
                            &params,
                            (u32::try_from(n.div_ceil(256))?, 1, 1),
                            (256, 1, 1),
                        )?;
                    }

                    OpKind::CastQuant { .. } => {
                        let b_x = self.resolve_binding(graph, plan, node.inputs[0])?;
                        let b_out = self.resolve_binding(graph, plan, node.outputs[0])?;
                        let n = graph
                            .tensor(node.outputs[0])
                            .shape
                            .numel(inputs.batch, inputs.seq_len);
                        let params = ElementwiseParams {
                            n: u32::try_from(n)?,
                            _p0: 0,
                            _p1: 0,
                            _p2: 0,
                        };
                        cmd.dispatch(
                            self.pipeline("siphon_copy_f32")?,
                            &[b_x, b_out],
                            &params,
                            (u32::try_from(n.div_ceil(256))?, 1, 1),
                            (256, 1, 1),
                        )?;
                    }

                    OpKind::Rope {
                        head_dim,
                        rope_theta,
                        partial_rotary_dim,
                        ..
                    } => {
                        let rot_dim = partial_rotary_dim.unwrap_or(*head_dim);
                        let pso = self.pipeline("siphon_rope_f32")?;

                        for pair in 0..2 {
                            let in_id = node.inputs[pair];
                            let out_id = node.outputs[pair];
                            let b_in = self.resolve_binding(graph, plan, in_id)?;
                            let b_out = self.resolve_binding(graph, plan, out_id)?;
                            let total = graph
                                .tensor(in_id)
                                .shape
                                .numel(inputs.batch, inputs.seq_len);
                            let num_heads = total / (rows * head_dim);
                            let params = RopeParams {
                                batch: batch_u32,
                                seq_len: seq_u32,
                                num_heads: u32::try_from(num_heads)?,
                                head_dim: u32::try_from(*head_dim)?,
                                rot_dim: u32::try_from(rot_dim)?,
                                rope_theta: *rope_theta as f32,
                                _p0: 0,
                                _p1: 0,
                            };
                            cmd.dispatch(
                                pso,
                                &[b_in, b_out],
                                &params,
                                (u32::try_from(num_heads)?, rows_u32, 1),
                                (128, 1, 1),
                            )?;
                        }
                    }

                    OpKind::Sdpa {
                        num_q_heads,
                        num_kv_heads,
                        head_dim,
                        causal,
                        sliding_window,
                        ..
                    } => {
                        ensure!(
                            *head_dim <= 256,
                            "Metal SDPA kernel supports head_dim <= 256 (got {head_dim})"
                        );
                        let b_q = self.resolve_binding(graph, plan, node.inputs[0])?;
                        let b_k = self.resolve_binding(graph, plan, node.inputs[1])?;
                        let b_v = self.resolve_binding(graph, plan, node.inputs[2])?;
                        let b_out = self.resolve_binding(graph, plan, node.outputs[0])?;
                        let params = SdpaParams {
                            batch: batch_u32,
                            seq_len: seq_u32,
                            num_q_heads: u32::try_from(*num_q_heads)?,
                            num_kv_heads: u32::try_from(*num_kv_heads)?,
                            head_dim: u32::try_from(*head_dim)?,
                            causal: u32::from(*causal),
                            sliding_window: u32::try_from(sliding_window.unwrap_or(0))?,
                            _pad: 0,
                        };
                        cmd.dispatch(
                            self.pipeline("siphon_sdpa_f32")?,
                            &[b_q, b_k, b_v, b_out],
                            &params,
                            (u32::try_from(*num_q_heads)?, rows_u32, 1),
                            (32, 1, 1),
                        )?;
                    }

                    OpKind::MoeRoute {
                        num_experts,
                        top_k,
                        norm_topk_prob,
                    } => {
                        ensure!(
                            *num_experts <= 512,
                            "Metal MoE router supports num_experts <= 512 (got {num_experts})"
                        );
                        let b_x = self.resolve_binding(graph, plan, node.inputs[0])?;
                        let b_w = self.resolve_binding(graph, plan, node.inputs[1])?;
                        let b_idx = self.resolve_binding(graph, plan, node.outputs[0])?;
                        let b_wt = self.resolve_binding(graph, plan, node.outputs[1])?;
                        let hidden = graph
                            .tensor(node.inputs[0])
                            .shape
                            .numel(inputs.batch, inputs.seq_len)
                            / rows;
                        let params = MoeRouteParams {
                            rows: rows_u32,
                            hidden_size: u32::try_from(hidden)?,
                            num_experts: u32::try_from(*num_experts)?,
                            top_k: u32::try_from(*top_k)?,
                            norm_topk_prob: u32::from(*norm_topk_prob),
                            _p0: 0,
                            _p1: 0,
                            _p2: 0,
                        };
                        cmd.dispatch(
                            self.pipeline("siphon_moe_route_topk_f32")?,
                            &[b_x, b_w, b_idx, b_wt],
                            &params,
                            (rows_u32, 1, 1),
                            (32, 8, 1),
                        )?;
                    }

                    OpKind::MoeExpertFfn {
                        num_experts,
                        top_k,
                        hidden_size,
                        intermediate_size,
                        ..
                    } => {
                        let b_x = self.resolve_binding(graph, plan, node.inputs[0])?;
                        let b_idx = self.resolve_binding(graph, plan, node.inputs[1])?;
                        let b_wt = self.resolve_binding(graph, plan, node.inputs[2])?;
                        let b_ew = self.resolve_binding(graph, plan, node.inputs[3])?;
                        let b_out = self.resolve_binding(graph, plan, node.outputs[0])?;
                        let params = MoeFfnParams {
                            rows: rows_u32,
                            num_experts: u32::try_from(*num_experts)?,
                            top_k: u32::try_from(*top_k)?,
                            hidden_size: u32::try_from(*hidden_size)?,
                            intermediate_size: u32::try_from(*intermediate_size)?,
                            _p0: 0,
                            _p1: 0,
                            _p2: 0,
                        };
                        cmd.dispatch(
                            self.pipeline("siphon_moe_expert_ffn_f32")?,
                            &[b_x, b_idx, b_wt, b_ew, b_out],
                            &params,
                            (rows_u32, 1, 1),
                            (32, 8, 1),
                        )?;
                    }

                    OpKind::LmHead {
                        vocab_size,
                        hidden_size,
                        ..
                    } => {
                        let b_x = self.resolve_binding(graph, plan, node.inputs[0])?;
                        let b_w = self.resolve_binding(graph, plan, node.inputs[1])?;
                        let b_out = self.resolve_binding(graph, plan, node.outputs[0])?;
                        let params = LmHeadParams {
                            rows: rows_u32,
                            hidden_size: u32::try_from(*hidden_size)?,
                            vocab_size: u32::try_from(*vocab_size)?,
                            _pad: 0,
                        };
                        cmd.dispatch(
                            self.pipeline("siphon_lm_head_f32")?,
                            &[b_x, b_w, b_out],
                            &params,
                            (u32::try_from(vocab_size.div_ceil(16))?, rows_u32, 1),
                            (32, 8, 1),
                        )?;
                    }

                    OpKind::Sample => {
                        let b_logits = self.resolve_binding(graph, plan, node.inputs[0])?;
                        let b_out = self.resolve_binding(graph, plan, node.outputs[0])?;
                        let vocab = graph
                            .tensor(node.inputs[0])
                            .shape
                            .numel(inputs.batch, inputs.seq_len)
                            / rows;
                        let params = SampleParams {
                            rows: rows_u32,
                            vocab_size: u32::try_from(vocab)?,
                            _p0: 0,
                            _p1: 0,
                        };
                        cmd.dispatch(
                            self.pipeline("siphon_sample_argmax_f32")?,
                            &[b_logits, b_out],
                            &params,
                            (rows_u32, 1, 1),
                            (256, 1, 1),
                        )?;
                    }

                    other => {
                        bail!(
                            "MetalGraphBackend does not yet implement op {} (node {})",
                            other.canonical_name(),
                            node.label
                        );
                    }
                }
            }

            self.last_gpu_time_secs = cmd.commit_and_wait()?;

            let arena = self
                .arena
                .as_ref()
                .context("Metal activation arena missing after commit")?;
            let mut outputs = HashMap::with_capacity(graph.outputs.len());
            for &out_id in &graph.outputs {
                let desc = graph.tensor(out_id);
                let numel = desc.shape.numel(inputs.batch, inputs.seq_len);
                let data = match desc.kind {
                    BufferKind::Activation => {
                        let alloc = plan.arena.get(out_id).with_context(|| {
                            format!("output activation {out_id} missing from arena")
                        })?;
                        match desc.dtype {
                            DType::U32 => TensorData::U32(arena.read_u32_at(alloc.offset, numel)?),
                            _ => TensorData::F32(arena.read_f32_at(alloc.offset, numel)?),
                        }
                    }
                    BufferKind::Input => inputs
                        .tensors
                        .get(&out_id)
                        .cloned()
                        .with_context(|| format!("missing passthrough input {out_id}"))?,
                    other => bail!("unsupported Metal graph output kind {other:?}"),
                };
                outputs.insert(out_id, data);
            }

            Ok(GraphOutputs { tensors: outputs })
        }
    }
}

#[cfg(not(target_os = "macos"))]
mod stub_impl {
    use std::{collections::BTreeMap, path::Path};

    use anyhow::bail;
    use siphon::graph::{
        BackendCaps, GraphBackend, GraphInputs, GraphOutputs, MemoryPlan, ModelGraph,
    };

    use crate::{GemvBenchStats, MetalDeviceInfo, Q4Block, jit::LoadedOverride};

    const UNSUPPORTED_MSG: &str = "Metal backend is only available on macOS";

    /// Non-macOS stub for [`MetalGraphBackend`] so workspace builds and clippy pass on Linux/Windows.
    pub struct MetalGraphBackend {
        _private: (),
    }

    impl MetalGraphBackend {
        /// Always returns an informative error on non-macOS targets.
        pub fn new() -> anyhow::Result<Self> {
            bail!("{UNSUPPORTED_MSG}");
        }

        /// Always returns an informative error on non-macOS targets.
        pub fn with_jit_dir(_jit_dir: Option<&Path>) -> anyhow::Result<Self> {
            bail!("{UNSUPPORTED_MSG}");
        }

        /// Unreachable on non-macOS targets.
        #[must_use]
        pub fn device_info(&self) -> &MetalDeviceInfo {
            unreachable!("{UNSUPPORTED_MSG}")
        }

        /// Unreachable on non-macOS targets.
        #[must_use]
        pub fn active_overrides(&self) -> &BTreeMap<String, LoadedOverride> {
            unreachable!("{UNSUPPORTED_MSG}")
        }

        /// Unreachable on non-macOS targets.
        #[must_use]
        pub const fn last_gpu_time_secs(&self) -> f64 {
            0.0
        }

        /// No-op on non-macOS targets.
        pub fn clear_weight_cache(&mut self) {}

        /// Always returns an informative error on non-macOS targets.
        pub fn run_linear_q4_f32(
            &mut self,
            _x: &[f32],
            _w_q4: &[Q4Block],
            _in_features: usize,
            _out_features: usize,
        ) -> anyhow::Result<(Vec<f32>, f64)> {
            bail!("{UNSUPPORTED_MSG}");
        }

        /// Always returns an informative error on non-macOS targets.
        pub fn benchmark_linear_f32(
            &mut self,
            _in_features: usize,
            _out_features: usize,
            _warmup: usize,
            _iters: usize,
        ) -> anyhow::Result<GemvBenchStats> {
            bail!("{UNSUPPORTED_MSG}");
        }

        /// Always returns an informative error on non-macOS targets.
        pub fn benchmark_linear_q4_f32(
            &mut self,
            _in_features: usize,
            _out_features: usize,
            _warmup: usize,
            _iters: usize,
        ) -> anyhow::Result<GemvBenchStats> {
            bail!("{UNSUPPORTED_MSG}");
        }
    }

    impl GraphBackend for MetalGraphBackend {
        fn name(&self) -> &'static str {
            "metal-stub"
        }

        fn caps(&self) -> BackendCaps {
            BackendCaps::metal()
        }

        fn execute(
            &mut self,
            _graph: &ModelGraph,
            _plan: &MemoryPlan,
            _inputs: &GraphInputs,
        ) -> anyhow::Result<GraphOutputs> {
            bail!("{UNSUPPORTED_MSG}");
        }
    }
}

#[cfg(target_os = "macos")]
pub use macos_impl::MetalGraphBackend;

#[cfg(not(target_os = "macos"))]
pub use stub_impl::MetalGraphBackend;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q4_block_roundtrip_and_layout() {
        let mut vals = [0.0_f32; Q4_BLOCK_SIZE];
        for (i, v) in vals.iter_mut().enumerate() {
            *v = ((i as f32) - 16.0) * 0.05;
        }
        let blk = Q4Block::quantize(&vals);
        let deq = blk.dequantize();
        let max_err = vals
            .iter()
            .zip(&deq)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_err < 0.1, "Q4 roundtrip error too high: {max_err}");
    }

    #[test]
    fn q4_g64_block_roundtrip_and_asymmetric_accuracy() {
        let mut vals = [0.0_f32; Q4_G64_BLOCK_SIZE];
        for (i, v) in vals.iter_mut().enumerate() {
            // Deliberately asymmetric range [0.20 .. 1.46] to exercise affine bias+scale.
            *v = 0.20 + (i as f32) * 0.02;
        }
        let blk = Q4G64Block::quantize(&vals);
        let deq = blk.dequantize();
        let max_err = vals
            .iter()
            .zip(&deq)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        // Step size is 1.26 / 15 = 0.084 -> half-step max error ~0.042.
        assert!(
            max_err < 0.05,
            "Q4G64 affine roundtrip error too high: {max_err}"
        );

        let mat = quantize_q4_g64_matrix(&vals, 1, Q4_G64_BLOCK_SIZE);
        assert_eq!(mat.qs.len(), 8);
        assert_eq!(mat.scales_biases.len(), 1);
        assert_eq!(mat.scales_biases[0], blk.scale_bias());
        assert_eq!(mat.qs.as_slice(), &blk.qs);
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn non_macos_stub_returns_informative_error() {
        let err = MetalGraphBackend::new().err().expect("stub must error");
        assert!(err.to_string().contains("only available on macOS"));
    }

    #[cfg(target_os = "macos")]
    mod macos_tests {
        use std::{collections::HashMap, fs};

        use siphon::{
            TransformerConfig,
            graph::{
                BackendCaps, BufferKind, DEFAULT_BUFFER_ALIGN, DType, GraphBackend,
                GraphBuildOptions, GraphInputs, ModelGraph, OpKind, ReferenceCpuBackend, Shape,
                TensorData, build_transformer_graph, optimize_graph, plan_memory,
            },
        };

        use super::*;

        fn deterministic_weights(graph: &ModelGraph) -> HashMap<String, Vec<f32>> {
            let mut weights = HashMap::new();
            let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
            let mut next_f32 = || -> f32 {
                seed = seed
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let bits = ((seed >> 40) as u32) as f32 / ((1u32 << 24) as f32);
                (bits - 0.5) * 0.25
            };

            for desc in &graph.tensors {
                if desc.kind != BufferKind::Weight {
                    continue;
                }
                let key = desc.weight_key.clone().unwrap_or_else(|| desc.name.clone());
                let numel = desc.shape.numel(1, 1);
                let is_norm = desc.name.contains("norm");
                let data: Vec<f32> = (0..numel)
                    .map(|_| {
                        if is_norm {
                            1.0 + next_f32() * 0.1
                        } else {
                            next_f32()
                        }
                    })
                    .collect();
                weights.insert(key, data);
            }
            weights
        }

        #[test]
        fn metal_device_discovery_apple_silicon() {
            let backend = MetalGraphBackend::with_jit_dir(None).unwrap();
            let info = backend.device_info();
            println!(
                "Metal GPU: {} | unified={} | working_set={:.1} GiB | max_buf={:.1} GiB | max_tg={}",
                info.name,
                info.has_unified_memory,
                info.recommended_max_working_set_size as f64 / (1024.0 * 1024.0 * 1024.0),
                info.max_buffer_length as f64 / (1024.0 * 1024.0 * 1024.0),
                info.max_threads_per_threadgroup,
            );
            assert_ne!(info.name, "");
            assert!(info.recommended_max_working_set_size > 0);
            assert!(info.max_threads_per_threadgroup >= 256);
        }

        #[test]
        fn metal_dense_transformer_unfused_and_fused_parity() {
            let cfg = TransformerConfig {
                model_type: "llama".to_owned(),
                hidden_size: 64,
                num_hidden_layers: 2,
                vocab_size: 48,
                num_attention_heads: 4,
                num_key_value_heads: Some(2),
                head_dim: Some(16),
                intermediate_size: Some(96),
                moe_intermediate_size: None,
                num_experts: None,
                num_experts_per_tok: None,
                max_position_embeddings: 128,
                rms_norm_eps: 1e-5,
                rope_theta: 10_000.0,
                tie_word_embeddings: false,
            };

            let opts = GraphBuildOptions::f32_reference();
            let unfused = build_transformer_graph(&cfg, &opts).unwrap();
            let fused_rep = optimize_graph(&unfused, &BackendCaps::metal());
            let fused = &fused_rep.graph;
            assert!(fused_rep.fused_count >= 5);

            let batch = 2;
            let seq_len = 4;
            let weights = deterministic_weights(&unfused);
            let tokens = vec![1u32, 7, 13, 29, 3, 19, 41, 5];

            let mut ref_backend = ReferenceCpuBackend::new();
            let mut metal_backend = MetalGraphBackend::with_jit_dir(None).unwrap();

            for (label, g) in [("unfused", &unfused), ("fused", fused)] {
                let plan = plan_memory(g, batch, seq_len, DEFAULT_BUFFER_ALIGN).unwrap();
                let mut inputs = GraphInputs {
                    batch,
                    seq_len,
                    tensors: HashMap::new(),
                    weights: weights.clone(),
                };
                inputs
                    .tensors
                    .insert(g.inputs[0], TensorData::U32(tokens.clone()));

                let ref_out = ref_backend.execute(g, &plan, &inputs).unwrap();
                let metal_out = metal_backend.execute(g, &plan, &inputs).unwrap();

                let a = ref_out.tensors[&g.outputs[0]].as_f32().unwrap();
                let b = metal_out.tensors[&g.outputs[0]].as_f32().unwrap();
                let max_diff = a
                    .iter()
                    .zip(b)
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0_f32, f32::max);
                println!(
                    "Metal dense {label}: max_diff={max_diff:.3e}, gpu_time={:.3} ms",
                    metal_backend.last_gpu_time_secs() * 1e3
                );
                assert!(
                    max_diff < 1e-4,
                    "Metal dense {label} parity failed: max_diff={max_diff}"
                );
            }
        }

        #[test]
        fn metal_moe_transformer_unfused_and_fused_parity() {
            let cfg = TransformerConfig {
                model_type: "qwen3_moe".to_owned(),
                hidden_size: 64,
                num_hidden_layers: 2,
                vocab_size: 32,
                num_attention_heads: 4,
                num_key_value_heads: Some(2),
                head_dim: Some(16),
                intermediate_size: None,
                moe_intermediate_size: Some(48),
                num_experts: Some(4),
                num_experts_per_tok: Some(2),
                max_position_embeddings: 128,
                rms_norm_eps: 1e-6,
                rope_theta: 10_000.0,
                tie_word_embeddings: false,
            };

            let opts = GraphBuildOptions::f32_reference();
            let unfused = build_transformer_graph(&cfg, &opts).unwrap();
            let fused_rep = optimize_graph(&unfused, &BackendCaps::metal());
            let fused = &fused_rep.graph;

            let batch = 1;
            let seq_len = 4;
            let weights = deterministic_weights(&unfused);
            let tokens = vec![2u32, 9, 14, 0];

            let mut ref_backend = ReferenceCpuBackend::new();
            let mut metal_backend = MetalGraphBackend::with_jit_dir(None).unwrap();

            for (label, g) in [("unfused", &unfused), ("fused", fused)] {
                let plan = plan_memory(g, batch, seq_len, DEFAULT_BUFFER_ALIGN).unwrap();
                let mut inputs = GraphInputs {
                    batch,
                    seq_len,
                    tensors: HashMap::new(),
                    weights: weights.clone(),
                };
                inputs
                    .tensors
                    .insert(g.inputs[0], TensorData::U32(tokens.clone()));

                let ref_out = ref_backend.execute(g, &plan, &inputs).unwrap();
                let metal_out = metal_backend.execute(g, &plan, &inputs).unwrap();

                let a = ref_out.tensors[&g.outputs[0]].as_f32().unwrap();
                let b = metal_out.tensors[&g.outputs[0]].as_f32().unwrap();
                let max_diff = a
                    .iter()
                    .zip(b)
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0_f32, f32::max);
                println!(
                    "Metal MoE {label}: max_diff={max_diff:.3e}, gpu_time={:.3} ms",
                    metal_backend.last_gpu_time_secs() * 1e3
                );
                assert!(
                    max_diff < 1e-4,
                    "Metal MoE {label} parity failed: max_diff={max_diff}"
                );
            }
        }

        #[test]
        fn metal_linear_q4_f32_parity() {
            let in_features = 512;
            let out_features = 64;
            let x: Vec<f32> = (0..in_features)
                .map(|i| ((i as f32) * 0.019).sin())
                .collect();
            let w: Vec<f32> = (0..out_features * in_features)
                .map(|i| ((i as f32) * 0.011).cos() * 0.4)
                .collect();
            let w_q4 = quantize_q4_matrix(&w, out_features, in_features);

            let mut metal = MetalGraphBackend::with_jit_dir(None).unwrap();
            let (gpu_out, _secs) = metal
                .run_linear_q4_f32(&x, &w_q4, in_features, out_features)
                .unwrap();

            let blocks_per_row = in_features / Q4_BLOCK_SIZE;
            let mut max_diff = 0.0_f32;
            for (o, &got) in gpu_out.iter().enumerate() {
                let mut ref_acc = 0.0_f32;
                for b in 0..blocks_per_row {
                    let deq = w_q4[o * blocks_per_row + b].dequantize();
                    for j in 0..Q4_BLOCK_SIZE {
                        ref_acc += x[b * Q4_BLOCK_SIZE + j] * deq[j];
                    }
                }
                max_diff = max_diff.max((got - ref_acc).abs());
            }
            println!("Metal Q4 GEMV parity: max_diff={max_diff:.3e}");
            assert!(max_diff < 1e-4, "Metal Q4 GEMV diverged: {max_diff}");
        }

        #[test]
        fn metal_jit_single_function_override_and_sha256() {
            let tmp_dir =
                std::env::temp_dir().join(format!("siphon_metal_jit_test_{}", std::process::id()));
            let _ = fs::remove_dir_all(&tmp_dir);
            fs::create_dir_all(&tmp_dir).unwrap();

            // Custom override for `siphon_add_f32`: scales the sum by 2.0 so we can prove
            // the runtime JIT override executed on the GPU instead of the embedded kernel.
            let custom_msl = r"
#include <metal_stdlib>
using namespace metal;
struct ElementwiseParams { uint n; uint _p0; uint _p1; uint _p2; };
kernel void siphon_add_f32(
    device const float *lhs [[buffer(0)]],
    device const float *rhs [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant ElementwiseParams &p [[buffer(3)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx < p.n) {
        out[idx] = (lhs[idx] + rhs[idx]) * 2.0f;
    }
}
";
            let expected_sha = jit::sha256_hex(custom_msl.as_bytes());
            fs::write(tmp_dir.join("siphon_add_f32.metal"), custom_msl).unwrap();
            let manifest = format!(
                r#"{{
  "schema_version": 1,
  "functions": {{
    "siphon_add_f32": {{
      "source": "siphon_add_f32.metal",
      "source_sha256": "{expected_sha}"
    }}
  }}
}}"#
            );
            fs::write(tmp_dir.join("manifest.json"), manifest).unwrap();

            let mut metal = MetalGraphBackend::with_jit_dir(Some(&tmp_dir)).unwrap();
            let ov = metal
                .active_overrides()
                .get("siphon_add_f32")
                .expect("siphon_add_f32 override should be active");
            assert_eq!(ov.sha256, expected_sha);

            let mut g = ModelGraph::new("jit_add_override");
            let a = g.add_input("a", DType::F32, Shape::tokens(8));
            let b = g.add_input("b", DType::F32, Shape::tokens(8));
            let out = g.add_activation("out", DType::F32, Shape::tokens(8));
            g.add_node(OpKind::Add, vec![a, b], vec![out], None, "add");
            g.mark_output(out);

            let plan = plan_memory(&g, 1, 1, DEFAULT_BUFFER_ALIGN).unwrap();
            let mut inputs = GraphInputs {
                batch: 1,
                seq_len: 1,
                tensors: HashMap::new(),
                weights: HashMap::new(),
            };
            inputs.tensors.insert(
                a,
                TensorData::F32(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]),
            );
            inputs.tensors.insert(
                b,
                TensorData::F32(vec![0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]),
            );

            let res = metal.execute(&g, &plan, &inputs).unwrap();
            let got = res.tensors[&out].as_f32().unwrap();
            let expected = vec![3.0, 5.0, 7.0, 9.0, 11.0, 13.0, 15.0, 17.0];
            for (g_v, e_v) in got.iter().zip(&expected) {
                assert!(
                    (g_v - e_v).abs() < 1e-6,
                    "JIT override output mismatch: got={g_v} expected={e_v}"
                );
            }

            let _ = fs::remove_dir_all(&tmp_dir);
        }
    }
}
