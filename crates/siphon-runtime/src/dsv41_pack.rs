//! Streaming sharded checkpoint packer for DeepSeek-V4.1-Flash producing ready-to-serve
//! Hugging Face directories (`*.safetensors` + `model.safetensors.index.json` + `dsv41_quant.json`).
//!
//! Supported recipes ([`Dsv41PackRecipe`]):
//! - **`spark-2x-3bpw`** (`Spark2x3Bpw`): Uniform max-quality — all 40 layers
//!   `w1/w3/w2 = AbsVq4d256` (`3.0625 bpw` g256, `GRID=9, CD=2`) -> `~193.8 GiB` MoE +
//!   `~9.3 GiB` untouched FP8/BF16 dense = `~203 GiB` across 2× DGX Sparks.
//! - **`spark-2x-2.9bpw`** / **`spark-2x-2.7bpw`** (`Spark2x29Bpw`): Extra headroom — protects
//!   sensitive `w2` (`3.8–4.5×` more sensitive than `w1/w3` on SwiGLU) with `w2 = AbsVq4d256`
//!   (`3.0625 bpw`) and `w1/w3 = AbsVq4096` (`2.5625 bpw`) -> `2.73 bpw`, `~173 GiB` MoE.
//! - **`spark-2x-w2-nvfp4`** (`Spark2xW2Nvfp4`): Zero quant loss on `w2` — `w2` kept 100%
//!   untouched native ModelOpt NVFP4 (`4.50 bpw`) + `w1/w3 = AbsVq4096` (`2.5625 bpw`) ->
//!   `3.21 bpw` avg, `~203 GiB` MoE.
//! - **`spark-2x-backheavy`** (`Spark2xBackHeavy`): Matches layer + `w2` sensitivity curve —
//!   front half (`0..N/2`) uses `w2 = AbsVq4d256` + `w1/w3 = AbsVq4096`, back half (`N/2..N`)
//!   uses `w2 = native NVFP4` + `w1/w3 = AbsVq4d256` -> `~3.14 bpw` avg, `~199 GiB` MoE.
//! - **`nvfp4`** (`Nvfp4`): Lossless contiguous-slab repack keeping ModelOpt NVFP4 intact
//!   (for 4× Sparks / multi-GPU nodes).
//!
//! Supports **stage-split output** (`stage: Option<(usize, usize)>`, e.g., `Some((0, 20))` for
//! Spark A + Engram shard symlinks, `Some((20, 40))` for Spark B + MTP + head + embed) and
//! streams one layer shard at a time so peak host RAM stays `< 16 GB`.

use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    fs::{self, File},
    io::{BufWriter, Read as _, Seek as _, SeekFrom, Write as _},
    path::{Path, PathBuf},
    time::Instant,
};

use anyhow::{Context as _, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{
    absvq::{
        MoeMatrixFormat, quantize_mxfp4_slab_to_absvq4d256, quantize_nvfp4_slab_to_absvq4d256,
        quantize_nvfp4_slab_to_absvq8d16, quantize_nvfp4_slab_to_absvq8d256,
        quantize_nvfp4_slab_to_absvq4096,
    },
    decoder_engine::transport::f32_to_fp8_e4m3,
    dsv41::Dsv41Config,
    dsv41_eval::Dsv41CalibStreamer,
    dsv41_ldlq::{
        Dsv41LdlqConfig, LayerLdlqFactors, LdlqExpertProj, OutputGainMode,
        quantize_nvfp4_slab_block256_ldlq, quantize_nvfp4_slab_full_ldlq,
    },
    engram::read_safetensors_header_json,
    nvfp4_host::{bf16_bits_to_f32, fp8_e4m3_to_f32, ue8m0_to_f32},
};

#[cfg(any(target_os = "linux", target_os = "windows"))]
use crate::{
    absvq::{ABSVQ_4D256_CB, ABSVQ_8D16_CB, ABSVQ_8D256_CB, ABSVQ_4096_CB},
    gpu::{Gpu, KernelArgs, load_module},
};

#[cfg(any(target_os = "linux", target_os = "windows"))]
struct GpuAbsVqPacker {
    gpu: Gpu,
    quant_4d256: cudarc::driver::CudaFunction,
    quant_4096: cudarc::driver::CudaFunction,
    quant_8d256: cudarc::driver::CudaFunction,
    quant_8d16: cudarc::driver::CudaFunction,
    ldlq: crate::dsv41_ldlq_gpu::GpuLdlqKernels,
    cb_4d256: cudarc::driver::CudaSlice<u8>,
    cb_4096: cudarc::driver::CudaSlice<u8>,
    cb_8d256: cudarc::driver::CudaSlice<u8>,
    cb_8d16: cudarc::driver::CudaSlice<u8>,
    _module: std::sync::Arc<cudarc::driver::CudaModule>,
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
impl GpuAbsVqPacker {
    fn new(device_ordinal: usize) -> Result<Self> {
        use siphon_kernels::{
            CanonicalBundleSpec, CanonicalKvPrecision, CanonicalMoeKind, KernelJitCache,
        };

        let gpu = Gpu::new(device_ordinal)
            .with_context(|| format!("opening CUDA device {device_ordinal} for AbsVQ packer"))?;
        let target = gpu.arch_caps().to_engine_target();
        let bundle_spec = CanonicalBundleSpec {
            weight_precisions: Vec::new(),
            kv_precision: CanonicalKvPrecision::Bf16,
            attention_modes: Vec::new(),
            moe: CanonicalMoeKind::None,
            include_dflash: false,
            include_nvfp4_embed: false,
            include_mamba2: false,
            include_frontier_ops: true,
        };
        let cache = KernelJitCache::default_root();
        let stem = "laminar_absvq_quant";
        let artifact = cache
            .compile_canonical_cuda_bundle(&target, stem, &bundle_spec)
            .context("compiling canonical AbsVQ quantizer CUDA bundle")?;
        let cubin_bytes = fs::read(&artifact.artifact_path).with_context(|| {
            format!(
                "reading compiled canonical cubin {}",
                artifact.artifact_path.display()
            )
        })?;
        let module = load_module(gpu.context(), stem, &cubin_bytes)?;
        let stream = gpu.stream();
        Ok(Self {
            quant_4d256: module
                .load_function("laminar_quant_nvfp4_to_absvq4d256")
                .context("loading laminar_quant_nvfp4_to_absvq4d256")?,
            quant_4096: module
                .load_function("laminar_quant_nvfp4_to_absvq4096")
                .context("loading laminar_quant_nvfp4_to_absvq4096")?,
            quant_8d256: module
                .load_function("laminar_quant_nvfp4_to_absvq8d256")
                .context("loading laminar_quant_nvfp4_to_absvq8d256")?,
            quant_8d16: module
                .load_function("laminar_quant_nvfp4_to_absvq8d16")
                .context("loading laminar_quant_nvfp4_to_absvq8d16")?,
            ldlq: crate::dsv41_ldlq_gpu::GpuLdlqKernels::load(&module)?,
            cb_4d256: stream.clone_htod(ABSVQ_4D256_CB.as_slice())?,
            cb_4096: stream.clone_htod(ABSVQ_4096_CB.as_slice())?,
            cb_8d256: stream.clone_htod(ABSVQ_8D256_CB.as_slice())?,
            cb_8d16: stream.clone_htod(ABSVQ_8D16_CB.as_slice())?,
            gpu,
            _module: module,
        })
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "quantizes one contiguous NVFP4 routed-expert slab on CUDA GPU in VRAM-bounded batches"
    )]
    fn quantize_slab(
        &self,
        fmt: MoeMatrixFormat,
        nvfp4_q: &[u8],
        nvfp4_s: &[u8],
        gs2: &[f32],
        n_experts: usize,
        out_dim: usize,
        in_dim: usize,
        group_shift: u32,
    ) -> Result<(Vec<u8>, Vec<u8>)> {
        use cudarc::driver::{DevicePtr as _, LaunchConfig};

        ensure!(
            in_dim.is_multiple_of(256),
            "in_dim ({in_dim}) must be a multiple of 256"
        );
        ensure!(gs2.len() == n_experts);
        let n_chunks = in_dim / 256;
        let (func, cb_gpu, row_code_bytes) = match fmt {
            MoeMatrixFormat::AbsVq4d256 => (&self.quant_4d256, &self.cb_4d256, n_chunks * 96),
            MoeMatrixFormat::AbsVq4096 => (&self.quant_4096, &self.cb_4096, n_chunks * 80),
            MoeMatrixFormat::AbsVq8d256 => (&self.quant_8d256, &self.cb_8d256, n_chunks * 64),
            MoeMatrixFormat::AbsVq8d16 => (&self.quant_8d16, &self.cb_8d16, n_chunks * 48),
            other => bail!("GpuAbsVqPacker does not handle {other:?}"),
        };
        let row_scale_bytes = (in_dim >> group_shift) * 2;
        let q_exp_bytes = out_dim * (in_dim / 2);
        let in_scale_exp_bytes = out_dim * (in_dim / 16);
        let code_exp_bytes = out_dim * row_code_bytes;
        let out_scale_exp_bytes = out_dim * row_scale_bytes;

        let mut codes_all = vec![0u8; n_experts * code_exp_bytes];
        let mut scales_all = vec![0u8; n_experts * out_scale_exp_bytes];

        // Cap per-launch GPU working set at ~512 MiB so packing succeeds even on 8 GB GPUs
        // while keeping full RTX 5090 / DGX Spark SM saturation.
        let bytes_per_expert =
            q_exp_bytes + in_scale_exp_bytes + code_exp_bytes + out_scale_exp_bytes;
        let experts_per_batch = (512 * 1024 * 1024 / bytes_per_expert.max(1)).clamp(1, n_experts);
        let stream = self.gpu.stream();

        for e0 in (0..n_experts).step_by(experts_per_batch) {
            let e1 = (e0 + experts_per_batch).min(n_experts);
            let ce = e1 - e0;
            let rows = ce * out_dim;

            let weight_q_gpu = stream.clone_htod(&nvfp4_q[e0 * q_exp_bytes..e1 * q_exp_bytes])?;
            let weight_scale_gpu =
                stream.clone_htod(&nvfp4_s[e0 * in_scale_exp_bytes..e1 * in_scale_exp_bytes])?;
            let gs2_gpu = stream.clone_htod(&gs2[e0..e1])?;
            let codes_gpu = stream.alloc_zeros::<u8>(rows * row_code_bytes)?;
            let scales_gpu = stream.alloc_zeros::<u8>(rows * row_scale_bytes)?;

            let mut args = KernelArgs::default();
            args.arg(weight_q_gpu.device_ptr(stream).0)
                .arg(weight_scale_gpu.device_ptr(stream).0)
                .arg(gs2_gpu.device_ptr(stream).0)
                .arg(cb_gpu.device_ptr(stream).0)
                .arg(codes_gpu.device_ptr(stream).0)
                .arg(scales_gpu.device_ptr(stream).0)
                .arg(rows as u32)
                .arg(in_dim as u32)
                .arg(out_dim as u32)
                .arg(group_shift);
            let cfg = LaunchConfig {
                grid_dim: (((rows * n_chunks) as u32).div_ceil(4), 1, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            };
            // SAFETY: exact ABI match for `laminar_quant_nvfp4_to_absvq{4d256,4096,8d256,8d16}`.
            unsafe { args.launch(stream, func, cfg) }?;

            stream.memcpy_dtoh(
                &codes_gpu,
                &mut codes_all[e0 * code_exp_bytes..e1 * code_exp_bytes],
            )?;
            stream.memcpy_dtoh(
                &scales_gpu,
                &mut scales_all[e0 * out_scale_exp_bytes..e1 * out_scale_exp_bytes],
            )?;
        }

        Ok((codes_all, scales_all))
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "quantizes one contiguous NVFP4 routed-expert slab on CUDA GPU using Hybrid Hessian LDLQ"
    )]
    fn quantize_slab_hybrid_ldlq_with_gain(
        &self,
        fmt: MoeMatrixFormat,
        proj: LdlqExpertProj,
        nvfp4_q: &[u8],
        nvfp4_s: &[u8],
        gs2: &[f32],
        n_experts: usize,
        out_dim: usize,
        in_dim: usize,
        group_shift: u32,
        layer_factors: &LayerLdlqFactors,
        active_list: Option<&[usize]>,
        output_gain: OutputGainMode,
    ) -> Result<(Vec<u8>, Vec<u8>, bool)> {
        let codebooks = crate::dsv41_ldlq_gpu::GpuAbsVqCodebooks {
            four_d_256: &self.cb_4d256,
            eight_d_4096: &self.cb_4096,
            eight_d_256: &self.cb_8d256,
            eight_d_16: &self.cb_8d16,
        };
        match proj {
            LdlqExpertProj::W1 | LdlqExpertProj::W3 => self.ldlq.quantize_nvfp4_slab_full_ldlq(
                &self.gpu,
                fmt,
                &codebooks,
                nvfp4_q,
                nvfp4_s,
                gs2,
                n_experts,
                out_dim,
                in_dim,
                group_shift,
                &layer_factors.w13,
                active_list,
                output_gain,
            ),
            LdlqExpertProj::W2 => self.ldlq.quantize_nvfp4_slab_block256_ldlq(
                &self.gpu,
                fmt,
                &codebooks,
                nvfp4_q,
                nvfp4_s,
                gs2,
                n_experts,
                out_dim,
                in_dim,
                group_shift,
                layer_factors,
                active_list,
                output_gain,
            ),
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "quantizes one contiguous NVFP4 routed-expert slab on CUDA GPU using unweighted T16/QTIP with optional GPU output-gain"
    )]
    fn quantize_slab_unweighted_with_gain(
        &self,
        fmt: MoeMatrixFormat,
        nvfp4_q: &[u8],
        nvfp4_s: &[u8],
        gs2: &[f32],
        n_experts: usize,
        out_dim: usize,
        in_dim: usize,
        group_shift: u32,
        output_gain: OutputGainMode,
    ) -> Result<(Vec<u8>, Vec<u8>, bool)> {
        let codebooks = crate::dsv41_ldlq_gpu::GpuAbsVqCodebooks {
            four_d_256: &self.cb_4d256,
            eight_d_4096: &self.cb_4096,
            eight_d_256: &self.cb_8d256,
            eight_d_16: &self.cb_8d16,
        };
        self.ldlq.quantize_nvfp4_slab_unweighted(
            &self.gpu,
            fmt,
            &codebooks,
            nvfp4_q,
            nvfp4_s,
            gs2,
            n_experts,
            out_dim,
            in_dim,
            group_shift,
            output_gain,
        )
    }
}

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
struct GpuAbsVqPacker;

/// Shared GPU-first (CUDA on Linux/Windows) / CPU-fallback AbsVQ slab quantizer reused by both
/// [`pack_dsv41_checkpoint`] and the streaming quantization evaluator in `dsv41_eval`.
pub(crate) struct AutoAbsVqQuantizer {
    gpu: Option<GpuAbsVqPacker>,
}

impl AutoAbsVqQuantizer {
    /// Returns whether CUDA GPU acceleration is active.
    #[cfg(all(test, any(target_os = "linux", target_os = "windows")))]
    #[must_use]
    pub(crate) const fn has_gpu(&self) -> bool {
        self.gpu.is_some()
    }

    /// Initializes CUDA AbsVQ quantizer when `try_gpu` is true (Linux/Windows); falls back to CPU.
    pub(crate) fn new(try_gpu: bool) -> Self {
        #[cfg(any(target_os = "linux", target_os = "windows"))]
        let gpu = if try_gpu {
            match GpuAbsVqPacker::new(0) {
                Ok(p) => Some(p),
                Err(err) => {
                    eprintln!(
                        "[absvq] CUDA GPU AbsVQ quantizer unavailable ({err:#}); falling back to CPU"
                    );
                    None
                }
            }
        } else {
            None
        };
        #[cfg(not(any(target_os = "linux", target_os = "windows")))]
        let gpu = {
            let _ = try_gpu;
            None
        };
        Self { gpu }
    }

    #[cfg(all(test, any(target_os = "linux", target_os = "windows")))]
    #[expect(
        clippy::too_many_arguments,
        reason = "thin wrapper around quantize_nvfp4_slab_with_gain with OutputGainMode::Off"
    )]
    pub(crate) fn quantize_nvfp4_slab(
        &self,
        fmt: MoeMatrixFormat,
        nvfp4_q: &[u8],
        nvfp4_s: &[u8],
        gs2: &[f32],
        n_experts: usize,
        out_dim: usize,
        in_dim: usize,
        group_shift: u32,
    ) -> Result<(Vec<u8>, Vec<u8>)> {
        let (c, s, _) = self.quantize_nvfp4_slab_with_gain(
            fmt,
            nvfp4_q,
            nvfp4_s,
            gs2,
            n_experts,
            out_dim,
            in_dim,
            group_shift,
            OutputGainMode::Off,
        )?;
        Ok((c, s))
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "quantizes a contiguous NVFP4 expert slab to AbsVQ/QTIP/T16 on GPU or CPU with optional in-VRAM T16 gain stats"
    )]
    pub(crate) fn quantize_nvfp4_slab_with_gain(
        &self,
        fmt: MoeMatrixFormat,
        nvfp4_q: &[u8],
        nvfp4_s: &[u8],
        gs2: &[f32],
        n_experts: usize,
        out_dim: usize,
        in_dim: usize,
        group_shift: u32,
        output_gain: OutputGainMode,
    ) -> Result<(Vec<u8>, Vec<u8>, bool)> {
        let n_rows = n_experts * out_dim;
        #[cfg(any(target_os = "linux", target_os = "windows"))]
        if let Some(ref gpu) = self.gpu {
            if matches!(
                fmt,
                MoeMatrixFormat::AbsVq4d256
                    | MoeMatrixFormat::AbsVq4096
                    | MoeMatrixFormat::AbsVq8d256
                    | MoeMatrixFormat::AbsVq8d16
            ) {
                let (c, s) = gpu.quantize_slab(
                    fmt,
                    nvfp4_q,
                    nvfp4_s,
                    gs2,
                    n_experts,
                    out_dim,
                    in_dim,
                    group_shift,
                )?;
                return Ok((c, s, false));
            }
            if group_shift == 8 && (fmt.is_qtip_v2() || fmt.is_t16()) {
                return gpu.quantize_slab_unweighted_with_gain(
                    fmt,
                    nvfp4_q,
                    nvfp4_s,
                    gs2,
                    n_experts,
                    out_dim,
                    in_dim,
                    group_shift,
                    output_gain,
                );
            }
        }
        #[cfg(not(any(target_os = "linux", target_os = "windows")))]
        let _ = (&self.gpu, output_gain);
        let (c, s) = match fmt {
            MoeMatrixFormat::AbsVq4d256 => quantize_nvfp4_slab_to_absvq4d256(
                nvfp4_q,
                nvfp4_s,
                gs2,
                n_rows,
                in_dim,
                group_shift,
            ),
            MoeMatrixFormat::AbsVq4096 => {
                quantize_nvfp4_slab_to_absvq4096(nvfp4_q, nvfp4_s, gs2, n_rows, in_dim, group_shift)
            }
            MoeMatrixFormat::AbsVq8d256 => quantize_nvfp4_slab_to_absvq8d256(
                nvfp4_q,
                nvfp4_s,
                gs2,
                n_rows,
                in_dim,
                group_shift,
            ),
            MoeMatrixFormat::AbsVq8d16 => {
                quantize_nvfp4_slab_to_absvq8d16(nvfp4_q, nvfp4_s, gs2, n_rows, in_dim, group_shift)
            }
            MoeMatrixFormat::QtipV2K3
            | MoeMatrixFormat::QtipV2K4
            | MoeMatrixFormat::QtipV2K5
            | MoeMatrixFormat::QtipV2K6
            | MoeMatrixFormat::QtipV2K7 => {
                let k_bits = fmt.qtip_v2_k_bits().expect("qtip k_bits");
                crate::qtip::quantize_nvfp4_slab_to_qtip_v2(
                    k_bits,
                    nvfp4_q,
                    nvfp4_s,
                    gs2,
                    n_rows,
                    in_dim,
                    group_shift,
                )
            }
            MoeMatrixFormat::T16K2
            | MoeMatrixFormat::T16K3
            | MoeMatrixFormat::T16K4
            | MoeMatrixFormat::T16K5
            | MoeMatrixFormat::T16K6
            | MoeMatrixFormat::T16K7
            | MoeMatrixFormat::T16K8 => {
                let k_bits = fmt.t16_k_bits().expect("t16 k_bits");
                crate::t16::quantize_nvfp4_slab_to_t16(
                    k_bits,
                    nvfp4_q,
                    nvfp4_s,
                    gs2,
                    n_rows,
                    in_dim,
                    group_shift,
                )
            }
            other => bail!("AutoAbsVqQuantizer does not handle {other:?}"),
        };
        Ok((c, s, false))
    }

    /// Quantizes a contiguous NVFP4 expert slab using Hybrid Hessian LDLQ (`Full-Dim` for `W1`/`W3`,
    /// `Block-256` for `W2`), dispatching to CUDA GPU when available and falling back to CPU.
    #[cfg(all(test, any(target_os = "linux", target_os = "windows")))]
    #[expect(
        clippy::too_many_arguments,
        reason = "thin wrapper around quantize_nvfp4_slab_hybrid_ldlq_with_gain with OutputGainMode::Off"
    )]
    pub(crate) fn quantize_nvfp4_slab_hybrid_ldlq(
        &self,
        fmt: MoeMatrixFormat,
        proj: LdlqExpertProj,
        nvfp4_q: &[u8],
        nvfp4_s: &[u8],
        gs2: &[f32],
        n_experts: usize,
        out_dim: usize,
        in_dim: usize,
        group_shift: u32,
        layer_factors: &LayerLdlqFactors,
        active_list: Option<&[usize]>,
    ) -> Result<(Vec<u8>, Vec<u8>)> {
        let (c, s, _) = self.quantize_nvfp4_slab_hybrid_ldlq_with_gain(
            fmt,
            proj,
            nvfp4_q,
            nvfp4_s,
            gs2,
            n_experts,
            out_dim,
            in_dim,
            group_shift,
            layer_factors,
            active_list,
            OutputGainMode::Off,
        )?;
        Ok((c, s))
    }

    /// Quantizes a contiguous NVFP4 expert slab using Hybrid Hessian LDLQ (`Full-Dim` for `W1`/`W3`,
    /// `Block-256` for `W2`), optionally applying GPU `laminar_ldlq_t16_gain_stats` in-VRAM when
    /// `fmt.is_t16()` and `output_gain in {DataFree, DataFreeVar}`.
    #[expect(
        clippy::too_many_arguments,
        reason = "quantizes a contiguous NVFP4 expert slab with Hybrid Hessian LDLQ on GPU or CPU with optional in-VRAM T16 gain stats"
    )]
    pub(crate) fn quantize_nvfp4_slab_hybrid_ldlq_with_gain(
        &self,
        fmt: MoeMatrixFormat,
        proj: LdlqExpertProj,
        nvfp4_q: &[u8],
        nvfp4_s: &[u8],
        gs2: &[f32],
        n_experts: usize,
        out_dim: usize,
        in_dim: usize,
        group_shift: u32,
        layer_factors: &LayerLdlqFactors,
        active_list: Option<&[usize]>,
        output_gain: OutputGainMode,
    ) -> Result<(Vec<u8>, Vec<u8>, bool)> {
        #[cfg(any(target_os = "linux", target_os = "windows"))]
        if let Some(ref gpu) = self.gpu
            && fmt.rotated_chunk_bytes().is_some()
        {
            return gpu.quantize_slab_hybrid_ldlq_with_gain(
                fmt,
                proj,
                nvfp4_q,
                nvfp4_s,
                gs2,
                n_experts,
                out_dim,
                in_dim,
                group_shift,
                layer_factors,
                active_list,
                output_gain,
            );
        }
        #[cfg(not(any(target_os = "linux", target_os = "windows")))]
        let _ = (&self.gpu, output_gain);
        let (c, s) = match proj {
            LdlqExpertProj::W1 | LdlqExpertProj::W3 => quantize_nvfp4_slab_full_ldlq(
                fmt,
                nvfp4_q,
                nvfp4_s,
                gs2,
                n_experts,
                out_dim,
                in_dim,
                group_shift,
                &layer_factors.w13,
                active_list,
            )?,
            LdlqExpertProj::W2 => quantize_nvfp4_slab_block256_ldlq(
                fmt,
                nvfp4_q,
                nvfp4_s,
                gs2,
                n_experts,
                out_dim,
                in_dim,
                group_shift,
                layer_factors,
                active_list,
            )?,
        };
        Ok((c, s, false))
    }
}

/// Manifest format identifier stored in `dsv41_quant.json`.
pub const DSV41_MANIFEST_FORMAT: &str = "siphon-dsv41-v1";
/// Manifest filename written into packed output directories.
pub const DSV41_MANIFEST_FILENAME: &str = "dsv41_quant.json";
/// Maximum bytes per non-layer output shard (embed/head/mtp/vision).
const MAX_MISC_SHARD_BYTES: usize = 4_500_000_000;

/// Supported DeepSeek-V4.1 packing recipes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Dsv41PackRecipe {
    /// Uniform max-quality: all layers `w1/w3/w2 = AbsVq4d256` (`3.0625 bpw` g256).
    #[serde(rename = "spark-2x-3bpw")]
    Spark2x3Bpw,
    /// Extra headroom (`w2`-protected): all layers `w2 = AbsVq4d256` (`3.0625 bpw`) +
    /// `w1/w3 = AbsVq4096` (`2.5625 bpw`, `2.73 bpw` avg, `~173 GiB` MoE).
    #[serde(rename = "spark-2x-2.9bpw")]
    Spark2x29Bpw,
    /// Zero quant loss on `w2`: all layers `w2 = native NVFP4` (`4.50 bpw`) +
    /// `w1/w3 = AbsVq4096` (`2.5625 bpw`, `3.21 bpw` avg, `~203 GiB` MoE).
    #[serde(rename = "spark-2x-w2-nvfp4")]
    Spark2xW2Nvfp4,
    /// Sensitivity-matched back-heavy split: front half (`layer < N/2`) uses `w2 = AbsVq4d256` +
    /// `w1/w3 = AbsVq4096`; back half (`layer >= N/2`) uses `w2 = native NVFP4` +
    /// `w1/w3 = AbsVq4d256` (`~3.14 bpw` avg, `~198.4 GiB` MoE).
    #[serde(rename = "spark-2x-backheavy")]
    Spark2xBackHeavy,
    /// Extra-headroom back-heavy split: `AbsVq4096` (`2.5625 bpw`) on `w1/w3` across ALL layers +
    /// `AbsVq4d256` (`3.0625 bpw`) on front-half `w2` (`L0..N/2`) + native NVFP4 (`4.50 bpw`) on
    /// back-half `w2` (`LN/2..N`) -> `2.97 bpw` avg, `~187.9 GiB` MoE (`~10.5 GiB` extra Spark B
    /// KV headroom vs `spark-2x-backheavy`).
    #[serde(rename = "spark-2x-heavy-2.6bpw")]
    Spark2xHeavy26Bpw,
    /// Back-heavy MoE (`spark-2x-backheavy`) + dense FP8-B32 matrices (`wq_b`, `wo_a`, `wo_b`,
    /// `shared_experts`) quantized to NVFP4 (`4.50 bpw`) to ~halve dense read traffic.
    #[serde(rename = "spark-2x-dense-nvfp4")]
    Spark2xDenseNvfp4,
    /// Asymmetric flagship 2.4-bpw recipe (`2.3958 bpw` avg MoE = `151.6 GiB` MoE + `16.2 GiB`
    /// untouched dense/embed/head/MTP = `167.8 GiB` total, `-42.2 GiB` smaller than
    /// `spark-2x-3bpw`): all layers `w1/w3 = AbsVq8d256` (`2.0625 bpw`) + `w2 = AbsVq4d256`
    /// (`3.0625 bpw`). Paired with Hybrid Hessian LDLQ (`--ldlq`), matches plain `3.06 bpw` on
    /// strict OOD.
    #[serde(rename = "spark-2x-2.4bpw-asym")]
    Spark2x24BpwAsym,
    /// Uniform 2-bpw compression (`2.0625 bpw` MoE = `~130.5 GiB` + NVFP4 dense `~7.5 GiB` =
    /// `~138 GiB`): all layers `w1/w3/w2 = AbsVq8d256` + NVFP4 dense.
    #[serde(rename = "spark-1x-2bpw")]
    Spark1x2Bpw,
    /// Extreme single-Spark / Axiom M5 Max compression (`~1.73 bpw` avg MoE = `~109.4 GiB` + NVFP4
    /// dense `~7.5 GiB` = `~117 GiB`, `< 120 GiB`): `w1/w3 = AbsVq8d16` (`1.5625 bpw`) +
    /// `w2 = AbsVq8d256` (`2.0625 bpw`) + NVFP4 dense.
    #[serde(rename = "spark-1x-extreme")]
    Spark1xExtreme,
    /// Uniform QTIP V=2 `K=5` (`2.5625 bpw` MoE = `~162.2 GiB` + `16.2 GiB` untouched dense =
    /// `~178.4 GiB`): all layers `w1/w3/w2 = QtipV2K5` (`64`-state tail-biting bitshift trellis).
    #[serde(rename = "qtip-2.56bpw")]
    Qtip256Bpw,
    /// Uniform QTIP V=2 `K=4` (`2.0625 bpw` MoE = `~130.5 GiB` + `16.2 GiB` untouched dense =
    /// `~146.7 GiB`): all layers `w1/w3/w2 = QtipV2K4` (`64`-state tail-biting bitshift trellis).
    #[serde(rename = "qtip-2.06bpw")]
    Qtip206Bpw,
    /// Uniform QTIP V=2 `K=3` (`1.5625 bpw` MoE = `~98.9 GiB` + `16.2 GiB` untouched dense =
    /// `~115.1 GiB`): all layers `w1/w3/w2 = QtipV2K3` (`64`-state tail-biting bitshift trellis).
    #[serde(rename = "qtip-1.56bpw")]
    Qtip156Bpw,
    /// Asymmetric 168 GiB QTIP recipe (`2.3958 bpw` avg MoE = `151.6 GiB` + `16.2 GiB` untouched
    /// dense = `167.8 GiB`, byte-identical twin of `spark-2x-2.4bpw-asym`): `w1/w3 = QtipV2K4`
    /// (`2.0625 bpw`) + `w2 = AbsVq4d256` (`3.0625 bpw`).
    #[serde(rename = "qtip-168gib-asym")]
    Qtip168GibAsym,
    /// Asymmetric 138 GiB QTIP recipe (`1.8958 bpw` avg MoE = `120.0 GiB` + `16.2 GiB` untouched
    /// dense = `136.2 GiB`): `w1/w3 = QtipV2K3` (`1.5625 bpw`) + `w2 = QtipV2K5` (`2.5625 bpw`).
    #[serde(rename = "qtip-138gib-asym")]
    Qtip138GibAsym,
    /// Asymmetric `< 120 GiB` single-Spark / Axiom M5 Max QTIP recipe (`1.7292 bpw` avg MoE =
    /// `109.4 GiB` + `~7.5 GiB` NVFP4 dense = `~117 GiB`, byte-identical twin of
    /// `spark-1x-extreme`): `w1/w3 = QtipV2K3` (`1.5625 bpw`) + `w2 = QtipV2K4` (`2.0625 bpw`) +
    /// NVFP4 dense.
    #[serde(rename = "qtip-120gib-asym")]
    Qtip120GibAsym,
    /// Uniform QTIP V=2 `K=6` (`3.0625 bpw` MoE = `~193.8 GiB` + `16.2 GiB` untouched dense =
    /// `~210.0 GiB`, byte-identical twin of `spark-2x-3bpw`): all layers `w1/w3/w2 = QtipV2K6`.
    #[serde(rename = "qtip-3.06bpw")]
    Qtip306Bpw,
    /// Uniform QTIP V=2 `K=7` (`3.5625 bpw` MoE = `~225.4 GiB` + `16.2 GiB` untouched dense =
    /// `~241.6 GiB`, `-57 GiB` smaller than NVFP4): all layers `w1/w3/w2 = QtipV2K7`.
    #[serde(rename = "qtip-3.56bpw")]
    Qtip356Bpw,
    /// Near-lossless asymmetric `< 225 GiB` QTIP recipe (`3.2292 bpw` avg MoE = `204.3 GiB` +
    /// `16.2 GiB` untouched dense = `~220.5 GiB`): `w1/w3 = QtipV2K6` (`3.0625 bpw`) +
    /// `w2 = QtipV2K7` (`3.5625 bpw`).
    #[serde(rename = "qtip-225gib-asym")]
    Qtip225GibAsym,
    /// Uniform `T16` Lookup-Free INT8 Trellis `K=2` (`1.0625 bpw` MoE = `~67.2 GiB` + `16.2 GiB`
    /// untouched dense = `~83.4 GiB`): all layers `w1/w3/w2 = T16K2` (`S=10`, `0 B` LUT, `__dp4a`).
    #[serde(rename = "t16-1.06bpw")]
    T16106Bpw,
    /// Uniform `T16` Lookup-Free INT8 Trellis `K=3` (`1.5625 bpw` MoE = `~98.9 GiB` + `16.2 GiB`
    /// untouched dense = `~115.1 GiB`): all layers `w1/w3/w2 = T16K3` (`S=10`, `0 B` LUT, `__dp4a`).
    #[serde(rename = "t16-1.56bpw")]
    T16156Bpw,
    /// Uniform `T16` Lookup-Free INT8 Trellis `K=4` (`2.0625 bpw` MoE = `~130.5 GiB` + `16.2 GiB`
    /// untouched dense = `~146.7 GiB`): all layers `w1/w3/w2 = T16K4` (`S=10`, `0 B` LUT, `__dp4a`).
    #[serde(rename = "t16-2.06bpw")]
    T16206Bpw,
    /// Uniform `T16` Lookup-Free INT8 Trellis `K=5` (`2.5625 bpw` MoE = `~162.2 GiB` + `16.2 GiB`
    /// untouched dense = `~178.4 GiB`): all layers `w1/w3/w2 = T16K5` (`S=10`, `0 B` LUT, `__dp4a`).
    #[serde(rename = "t16-2.56bpw")]
    T16256Bpw,
    /// Uniform `T16` Lookup-Free INT8 Trellis `K=6` (`3.0625 bpw` MoE = `~193.8 GiB` + `16.2 GiB`
    /// untouched dense = `~210.0 GiB`): all layers `w1/w3/w2 = T16K6` (`S=10`, `0 B` LUT, `__dp4a`).
    #[serde(rename = "t16-3.06bpw")]
    T16306Bpw,
    /// Uniform `T16` Lookup-Free INT8 Trellis `K=7` (`3.5625 bpw` MoE = `~225.4 GiB` + `16.2 GiB`
    /// untouched dense = `~241.6 GiB`): all layers `w1/w3/w2 = T16K7` (`S=10`, `0 B` LUT, `__dp4a`).
    #[serde(rename = "t16-3.56bpw")]
    T16356Bpw,
    /// Uniform `T16` Lookup-Free INT8 Trellis `K=8` (`4.0625 bpw` MoE = `~257.1 GiB` + `16.2 GiB`
    /// untouched dense = `~273.3 GiB`): all layers `w1/w3/w2 = T16K8` (`S=10`, `0 B` LUT, `__dp4a`).
    #[serde(rename = "t16-4.06bpw")]
    T16406Bpw,
    /// Near-lossless asymmetric `< 225 GiB` `T16` recipe (`3.2292 bpw` avg MoE = `204.3 GiB` +
    /// `16.2 GiB` untouched dense = `~220.5 GiB`): `w1/w3 = T16K6` (`3.0625 bpw`) +
    /// `w2 = T16K7` (`3.5625 bpw`).
    #[serde(rename = "t16-225gib-asym")]
    T16225GibAsym,
    /// Mac-128G zero-paging `T16` knapsack schedule (`91.49 GiB` routed + `6.82 GiB` FP8 dense +
    /// `3.11 GiB` `T16-K3` `DSpark` = `101.6 GiB` GPU total, staying `~6 GiB` below macOS's
    /// default `107.52 GiB` Metal working-set limit with zero `sysctl`; all 40 layers keep
    /// `w2 = T16K3`, early layers `0..3` and `39` stay `(K3, K3)`).
    #[serde(rename = "t16-102g-mac")]
    T16Knapsack102GMac,
    /// Mac-128G v2 zero-paging `T16` + `NVFP4`-dense schedule (`32/40` layers at full `K3/K3/K3`,
    /// only `8` late layers `L28..34, L37` at `K2/K2/K3`; `top6` dense in ModelOpt `NVFP4` on
    /// `L2..38` while keeping `L0, L1, L39` dense in FP8; native `NVFP4` `lm_head` + `DSpark`
    /// dense = `~101.9 GiB` wired GPU RAM, `~5.6 GiB` under macOS default `107.52 GiB` limit).
    #[serde(rename = "t16-102g-mac-v2")]
    T16Knapsack102GMacV2,
    /// Single-96GB-GPU (`RTX PRO 6000 Blackwell`) pure-VRAM `T16` knapsack schedule (`81.8 GiB`
    /// routed + `6.82 GiB` FP8 dense + `3.11 GiB` `T16-K3` `DSpark` = `91.9 GiB` VRAM total,
    /// leaving `~4.1 GiB` free VRAM for NVFP4 KV cache and CUDA graphs with zero CPU misses).
    #[serde(rename = "t16-92g-pro")]
    T16Knapsack92GPro,
    /// Globally optimal 40-layer `T16` knapsack schedule targeting `124.1 GiB` total (`1.706 bpw`
    /// avg MoE + untouched FP8 dense; fits comfortably on a single 128 GiB DGX Spark / M5 Max).
    #[serde(rename = "t16-124g-knapsack")]
    T16Knapsack124G,
    /// Globally optimal 40-layer `T16` knapsack schedule targeting `137.0 GiB` total (`1.911 bpw`
    /// avg MoE + untouched FP8 dense).
    #[serde(rename = "t16-137g-knapsack")]
    T16Knapsack137G,
    /// Globally optimal 40-layer pure-`T16` knapsack schedule targeting `166.8 GiB` total
    /// (`2.382 bpw` avg MoE + untouched FP8 dense).
    #[serde(rename = "t16-167g-knapsack")]
    T16Knapsack167G,
    /// Lossless contiguous-slab repack keeping ModelOpt NVFP4 intact.
    #[serde(rename = "nvfp4")]
    Nvfp4,
}

const T16_KNAPSACK_102G_MAC_SCHEDULE: [(MoeMatrixFormat, MoeMatrixFormat); 40] = {
    use MoeMatrixFormat::{T16K2 as K2, T16K3 as K3};
    [
        // L00..L09
        (K3, K3),
        (K3, K3),
        (K3, K3),
        (K3, K3),
        (K2, K3),
        (K3, K3),
        (K3, K3),
        (K3, K3),
        (K3, K3),
        (K3, K3),
        // L10..L19
        (K3, K3),
        (K3, K3),
        (K3, K3),
        (K3, K3),
        (K3, K3),
        (K2, K3),
        (K3, K3),
        (K3, K3),
        (K3, K3),
        (K2, K3),
        // L20..L29
        (K2, K3),
        (K2, K3),
        (K3, K3),
        (K2, K3),
        (K3, K3),
        (K3, K3),
        (K3, K3),
        (K3, K3),
        (K2, K3),
        (K2, K3),
        // L30..L39
        (K2, K3),
        (K2, K3),
        (K2, K3),
        (K2, K3),
        (K2, K3),
        (K3, K3),
        (K3, K3),
        (K2, K3),
        (K3, K3),
        (K3, K3),
    ]
};

const T16_KNAPSACK_92G_PRO_SCHEDULE: [(MoeMatrixFormat, MoeMatrixFormat); 40] = {
    use MoeMatrixFormat::{T16K2 as K2, T16K3 as K3};
    [
        // L00..L09
        (K2, K2),
        (K2, K2),
        (K2, K2),
        (K2, K3),
        (K2, K3),
        (K3, K3),
        (K3, K3),
        (K3, K3),
        (K3, K3),
        (K3, K3),
        // L10..L19
        (K2, K3),
        (K3, K3),
        (K2, K3),
        (K2, K3),
        (K3, K3),
        (K2, K2),
        (K3, K3),
        (K3, K3),
        (K3, K3),
        (K2, K2),
        // L20..L29
        (K2, K2),
        (K2, K3),
        (K2, K3),
        (K2, K3),
        (K3, K3),
        (K3, K3),
        (K2, K3),
        (K2, K3),
        (K2, K3),
        (K2, K2),
        // L30..L39
        (K2, K2),
        (K2, K2),
        (K2, K2),
        (K2, K3),
        (K2, K2),
        (K2, K3),
        (K3, K3),
        (K2, K2),
        (K2, K3),
        (K3, K3),
    ]
};

const T16_KNAPSACK_124G_SCHEDULE: [(MoeMatrixFormat, MoeMatrixFormat); 40] = {
    use MoeMatrixFormat::{T16K3 as K3, T16K4 as K4, T16K5 as K5};
    [
        // L00..L09
        (K3, K3),
        (K3, K3),
        (K3, K3),
        (K3, K3),
        (K3, K3),
        (K3, K4),
        (K4, K4),
        (K3, K4),
        (K3, K4),
        (K3, K4),
        // L10..L19
        (K3, K4),
        (K3, K4),
        (K3, K4),
        (K3, K3),
        (K3, K4),
        (K3, K3),
        (K4, K4),
        (K4, K5),
        (K4, K4),
        (K3, K3),
        // L20..L29
        (K3, K3),
        (K3, K3),
        (K3, K4),
        (K3, K3),
        (K3, K4),
        (K3, K4),
        (K3, K3),
        (K3, K4),
        (K3, K3),
        (K3, K3),
        // L30..L39
        (K3, K3),
        (K3, K3),
        (K3, K3),
        (K3, K3),
        (K3, K3),
        (K3, K4),
        (K5, K5),
        (K3, K3),
        (K3, K4),
        (K3, K4),
    ]
};

const T16_KNAPSACK_137G_SCHEDULE: [(MoeMatrixFormat, MoeMatrixFormat); 40] = {
    use MoeMatrixFormat::{T16K3 as K3, T16K4 as K4, T16K5 as K5};
    [
        // L00..L09
        (K3, K3),
        (K3, K3),
        (K3, K3),
        (K3, K4),
        (K3, K4),
        (K4, K5),
        (K4, K5),
        (K4, K5),
        (K4, K4),
        (K4, K4),
        // L10..L19
        (K4, K4),
        (K4, K5),
        (K4, K4),
        (K3, K4),
        (K4, K5),
        (K3, K3),
        (K4, K5),
        (K5, K5),
        (K4, K5),
        (K3, K3),
        // L20..L29
        (K3, K4),
        (K3, K4),
        (K3, K4),
        (K3, K4),
        (K4, K5),
        (K4, K5),
        (K3, K4),
        (K4, K4),
        (K3, K4),
        (K3, K4),
        // L30..L39
        (K3, K4),
        (K3, K3),
        (K3, K3),
        (K3, K4),
        (K3, K3),
        (K4, K4),
        (K5, K5),
        (K3, K3),
        (K3, K4),
        (K4, K5),
    ]
};

const T16_KNAPSACK_167G_SCHEDULE: [(MoeMatrixFormat, MoeMatrixFormat); 40] = {
    use MoeMatrixFormat::{T16K3 as K3, T16K4 as K4, T16K5 as K5, T16K6 as K6};
    [
        // L00..L09
        (K3, K3),
        (K3, K3),
        (K3, K4),
        (K4, K5),
        (K4, K5),
        (K5, K6),
        (K5, K6),
        (K5, K6),
        (K5, K6),
        (K5, K6),
        // L10..L19
        (K5, K5),
        (K5, K6),
        (K5, K5),
        (K4, K5),
        (K5, K6),
        (K3, K4),
        (K5, K6),
        (K6, K6),
        (K5, K6),
        (K4, K4),
        // L20..L29
        (K4, K5),
        (K4, K5),
        (K5, K5),
        (K4, K5),
        (K5, K6),
        (K5, K6),
        (K5, K5),
        (K5, K5),
        (K4, K5),
        (K4, K5),
        // L30..L39
        (K4, K5),
        (K4, K4),
        (K4, K5),
        (K4, K5),
        (K4, K5),
        (K4, K6),
        (K6, K6),
        (K3, K4),
        (K4, K5),
        (K4, K6),
    ]
};

impl Dsv41PackRecipe {
    /// Parses a CLI `--recipe` string into a [`Dsv41PackRecipe`].
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "spark-2x-3bpw" | "3bpw" => Ok(Self::Spark2x3Bpw),
            "spark-2x-2.9bpw" | "spark-2x-2.7bpw" | "2.9bpw" | "2.7bpw" => Ok(Self::Spark2x29Bpw),
            "spark-2x-w2-nvfp4" | "w2-nvfp4" => Ok(Self::Spark2xW2Nvfp4),
            "spark-2x-backheavy" | "backheavy" => Ok(Self::Spark2xBackHeavy),
            "spark-2x-heavy-2.6bpw" | "heavy-2.6bpw" => Ok(Self::Spark2xHeavy26Bpw),
            "spark-2x-dense-nvfp4" | "dense-nvfp4" => Ok(Self::Spark2xDenseNvfp4),
            "spark-2x-2.4bpw-asym" | "2.4bpw-asym" | "2.4bpw" => Ok(Self::Spark2x24BpwAsym),
            "spark-1x-2bpw" | "1x-2bpw" | "2bpw" => Ok(Self::Spark1x2Bpw),
            "spark-1x-extreme" | "1x-extreme" => Ok(Self::Spark1xExtreme),
            "qtip-2.56bpw" | "qtip-k5" | "qtip_v2_k5" | "qtipv2k5" => Ok(Self::Qtip256Bpw),
            "qtip-2.06bpw" | "qtip-k4" | "qtip_v2_k4" | "qtipv2k4" => Ok(Self::Qtip206Bpw),
            "qtip-1.56bpw" | "qtip-k3" | "qtip_v2_k3" | "qtipv2k3" => Ok(Self::Qtip156Bpw),
            "qtip-168gib-asym" => Ok(Self::Qtip168GibAsym),
            "qtip-138gib-asym" => Ok(Self::Qtip138GibAsym),
            "qtip-120gib-asym" => Ok(Self::Qtip120GibAsym),
            "qtip-3.06bpw" | "qtip-k6" | "qtip_v2_k6" | "qtipv2k6" => Ok(Self::Qtip306Bpw),
            "qtip-3.56bpw" | "qtip-k7" | "qtip_v2_k7" | "qtipv2k7" => Ok(Self::Qtip356Bpw),
            "qtip-225gib-asym" => Ok(Self::Qtip225GibAsym),
            "t16-1.06bpw" | "t16-k2" | "t16_k2" | "t16k2" => Ok(Self::T16106Bpw),
            "t16-1.56bpw" | "t16-k3" | "t16_k3" | "t16k3" => Ok(Self::T16156Bpw),
            "t16-2.06bpw" | "t16-k4" | "t16_k4" | "t16k4" => Ok(Self::T16206Bpw),
            "t16-2.56bpw" | "t16-k5" | "t16_k5" | "t16k5" => Ok(Self::T16256Bpw),
            "t16-3.06bpw" | "t16-k6" | "t16_k6" | "t16k6" => Ok(Self::T16306Bpw),
            "t16-3.56bpw" | "t16-k7" | "t16_k7" | "t16k7" => Ok(Self::T16356Bpw),
            "t16-4.06bpw" | "t16-k8" | "t16_k8" | "t16k8" => Ok(Self::T16406Bpw),
            "t16-225gib-asym" => Ok(Self::T16225GibAsym),
            "t16-102g-mac" | "t16-102g" => Ok(Self::T16Knapsack102GMac),
            "t16-102g-mac-v2" | "t16-102g-v2" => Ok(Self::T16Knapsack102GMacV2),
            "t16-92g-pro" | "t16-92g" => Ok(Self::T16Knapsack92GPro),
            "t16-124g-knapsack" | "t16-124g" => Ok(Self::T16Knapsack124G),
            "t16-137g-knapsack" | "t16-137g" => Ok(Self::T16Knapsack137G),
            "t16-167g-knapsack" | "t16-167g" => Ok(Self::T16Knapsack167G),
            "nvfp4" => Ok(Self::Nvfp4),
            other => bail!(
                "unknown DeepSeek-V4.1 pack recipe `{other}`; expected one of: \
                 spark-2x-3bpw, spark-2x-2.9bpw, spark-2x-2.7bpw, spark-2x-w2-nvfp4, \
                 spark-2x-backheavy, spark-2x-heavy-2.6bpw, spark-2x-dense-nvfp4, \
                 spark-2x-2.4bpw-asym, spark-1x-2bpw, spark-1x-extreme, \
                 qtip-3.56bpw, qtip-3.06bpw, qtip-2.56bpw, qtip-2.06bpw, qtip-1.56bpw, \
                 qtip-225gib-asym, qtip-168gib-asym, qtip-138gib-asym, qtip-120gib-asym, \
                 t16-k2, t16-k3, t16-k4, t16-k5, t16-k6, t16-k7, t16-k8, \
                 t16-225gib-asym, t16-92g-pro, t16-102g-mac, t16-124g-knapsack, t16-137g-knapsack, t16-167g-knapsack, nvfp4"
            ),
        }
    }

    /// Canonical string identifier for manifests and logs.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Spark2x3Bpw => "spark-2x-3bpw",
            Self::Spark2x29Bpw => "spark-2x-2.9bpw",
            Self::Spark2xW2Nvfp4 => "spark-2x-w2-nvfp4",
            Self::Spark2xBackHeavy => "spark-2x-backheavy",
            Self::Spark2xHeavy26Bpw => "spark-2x-heavy-2.6bpw",
            Self::Spark2xDenseNvfp4 => "spark-2x-dense-nvfp4",
            Self::Spark2x24BpwAsym => "spark-2x-2.4bpw-asym",
            Self::Spark1x2Bpw => "spark-1x-2bpw",
            Self::Spark1xExtreme => "spark-1x-extreme",
            Self::Qtip256Bpw => "qtip-2.56bpw",
            Self::Qtip206Bpw => "qtip-2.06bpw",
            Self::Qtip156Bpw => "qtip-1.56bpw",
            Self::Qtip168GibAsym => "qtip-168gib-asym",
            Self::Qtip138GibAsym => "qtip-138gib-asym",
            Self::Qtip120GibAsym => "qtip-120gib-asym",
            Self::Qtip306Bpw => "qtip-3.06bpw",
            Self::Qtip356Bpw => "qtip-3.56bpw",
            Self::Qtip225GibAsym => "qtip-225gib-asym",
            Self::T16106Bpw => "t16-1.06bpw",
            Self::T16156Bpw => "t16-1.56bpw",
            Self::T16206Bpw => "t16-2.06bpw",
            Self::T16256Bpw => "t16-2.56bpw",
            Self::T16306Bpw => "t16-3.06bpw",
            Self::T16356Bpw => "t16-3.56bpw",
            Self::T16406Bpw => "t16-4.06bpw",
            Self::T16225GibAsym => "t16-225gib-asym",
            Self::T16Knapsack102GMac => "t16-102g-mac",
            Self::T16Knapsack102GMacV2 => "t16-102g-mac-v2",
            Self::T16Knapsack92GPro => "t16-92g-pro",
            Self::T16Knapsack124G => "t16-124g-knapsack",
            Self::T16Knapsack137G => "t16-137g-knapsack",
            Self::T16Knapsack167G => "t16-167g-knapsack",
            Self::Nvfp4 => "nvfp4",
        }
    }

    /// Whether this recipe also quantizes dense FP8-B32 matrices (`wq_b`, `wo_a`, `wo_b`,
    /// `shared_experts`) to NVFP4 (`4.5 bpw`).
    #[must_use]
    pub const fn quantizes_dense_nvfp4(self) -> bool {
        matches!(
            self,
            Self::Spark2xDenseNvfp4
                | Self::Spark1x2Bpw
                | Self::Spark1xExtreme
                | Self::Qtip120GibAsym
                | Self::T16Knapsack102GMacV2
        )
    }

    /// Log2 scale group size (`8` = g256 for AbsVQ/QTIP recipes, `4` = block-16 for pure NVFP4).
    #[must_use]
    pub const fn group_shift(self) -> u32 {
        match self {
            Self::Spark2x3Bpw
            | Self::Spark2x29Bpw
            | Self::Spark2xW2Nvfp4
            | Self::Spark2xBackHeavy
            | Self::Spark2xHeavy26Bpw
            | Self::Spark2xDenseNvfp4
            | Self::Spark2x24BpwAsym
            | Self::Spark1x2Bpw
            | Self::Spark1xExtreme
            | Self::Qtip256Bpw
            | Self::Qtip206Bpw
            | Self::Qtip156Bpw
            | Self::Qtip168GibAsym
            | Self::Qtip138GibAsym
            | Self::Qtip120GibAsym
            | Self::Qtip306Bpw
            | Self::Qtip356Bpw
            | Self::Qtip225GibAsym
            | Self::T16106Bpw
            | Self::T16156Bpw
            | Self::T16206Bpw
            | Self::T16256Bpw
            | Self::T16306Bpw
            | Self::T16356Bpw
            | Self::T16406Bpw
            | Self::T16225GibAsym
            | Self::T16Knapsack102GMac
            | Self::T16Knapsack102GMacV2
            | Self::T16Knapsack92GPro
            | Self::T16Knapsack124G
            | Self::T16Knapsack137G
            | Self::T16Knapsack167G => 8,
            Self::Nvfp4 => 4,
        }
    }

    /// Returns `(w1_fmt, w3_fmt, w2_fmt)` for decoder layer `layer_id` out of `num_hidden_layers`.
    #[must_use]
    #[expect(
        clippy::too_many_lines,
        reason = "declarative table mapping every named pack recipe to its (w1, w3, w2) MoE formats"
    )]
    pub const fn layer_formats_for_layer(
        self,
        layer_id: usize,
        num_hidden_layers: usize,
    ) -> (MoeMatrixFormat, MoeMatrixFormat, MoeMatrixFormat) {
        match self {
            Self::Spark2x3Bpw => (
                MoeMatrixFormat::AbsVq4d256,
                MoeMatrixFormat::AbsVq4d256,
                MoeMatrixFormat::AbsVq4d256,
            ),
            Self::Spark2x29Bpw => (
                MoeMatrixFormat::AbsVq4096,
                MoeMatrixFormat::AbsVq4096,
                MoeMatrixFormat::AbsVq4d256,
            ),
            Self::Spark2xW2Nvfp4 => (
                MoeMatrixFormat::AbsVq4096,
                MoeMatrixFormat::AbsVq4096,
                MoeMatrixFormat::Nvfp4,
            ),
            Self::Spark2xBackHeavy | Self::Spark2xDenseNvfp4 => {
                if layer_id < num_hidden_layers / 2 {
                    (
                        MoeMatrixFormat::AbsVq4096,
                        MoeMatrixFormat::AbsVq4096,
                        MoeMatrixFormat::AbsVq4d256,
                    )
                } else {
                    (
                        MoeMatrixFormat::AbsVq4d256,
                        MoeMatrixFormat::AbsVq4d256,
                        MoeMatrixFormat::Nvfp4,
                    )
                }
            }
            Self::Spark2xHeavy26Bpw => {
                if layer_id < num_hidden_layers / 2 {
                    (
                        MoeMatrixFormat::AbsVq4096,
                        MoeMatrixFormat::AbsVq4096,
                        MoeMatrixFormat::AbsVq4d256,
                    )
                } else {
                    (
                        MoeMatrixFormat::AbsVq4096,
                        MoeMatrixFormat::AbsVq4096,
                        MoeMatrixFormat::Nvfp4,
                    )
                }
            }
            Self::Spark2x24BpwAsym => (
                MoeMatrixFormat::AbsVq8d256,
                MoeMatrixFormat::AbsVq8d256,
                MoeMatrixFormat::AbsVq4d256,
            ),
            Self::Spark1x2Bpw => (
                MoeMatrixFormat::AbsVq8d256,
                MoeMatrixFormat::AbsVq8d256,
                MoeMatrixFormat::AbsVq8d256,
            ),
            Self::Spark1xExtreme => (
                MoeMatrixFormat::AbsVq8d16,
                MoeMatrixFormat::AbsVq8d16,
                MoeMatrixFormat::AbsVq8d256,
            ),
            Self::Qtip256Bpw => (
                MoeMatrixFormat::QtipV2K5,
                MoeMatrixFormat::QtipV2K5,
                MoeMatrixFormat::QtipV2K5,
            ),
            Self::Qtip206Bpw => (
                MoeMatrixFormat::QtipV2K4,
                MoeMatrixFormat::QtipV2K4,
                MoeMatrixFormat::QtipV2K4,
            ),
            Self::Qtip156Bpw => (
                MoeMatrixFormat::QtipV2K3,
                MoeMatrixFormat::QtipV2K3,
                MoeMatrixFormat::QtipV2K3,
            ),
            Self::Qtip168GibAsym => (
                MoeMatrixFormat::QtipV2K4,
                MoeMatrixFormat::QtipV2K4,
                MoeMatrixFormat::AbsVq4d256,
            ),
            Self::Qtip138GibAsym => (
                MoeMatrixFormat::QtipV2K3,
                MoeMatrixFormat::QtipV2K3,
                MoeMatrixFormat::QtipV2K5,
            ),
            Self::Qtip120GibAsym => (
                MoeMatrixFormat::QtipV2K3,
                MoeMatrixFormat::QtipV2K3,
                MoeMatrixFormat::QtipV2K4,
            ),
            Self::Qtip306Bpw => (
                MoeMatrixFormat::QtipV2K6,
                MoeMatrixFormat::QtipV2K6,
                MoeMatrixFormat::QtipV2K6,
            ),
            Self::Qtip356Bpw => (
                MoeMatrixFormat::QtipV2K7,
                MoeMatrixFormat::QtipV2K7,
                MoeMatrixFormat::QtipV2K7,
            ),
            Self::Qtip225GibAsym => (
                MoeMatrixFormat::QtipV2K6,
                MoeMatrixFormat::QtipV2K6,
                MoeMatrixFormat::QtipV2K7,
            ),
            Self::T16106Bpw => (
                MoeMatrixFormat::T16K2,
                MoeMatrixFormat::T16K2,
                MoeMatrixFormat::T16K2,
            ),
            Self::T16156Bpw => (
                MoeMatrixFormat::T16K3,
                MoeMatrixFormat::T16K3,
                MoeMatrixFormat::T16K3,
            ),
            Self::T16206Bpw => (
                MoeMatrixFormat::T16K4,
                MoeMatrixFormat::T16K4,
                MoeMatrixFormat::T16K4,
            ),
            Self::T16256Bpw => (
                MoeMatrixFormat::T16K5,
                MoeMatrixFormat::T16K5,
                MoeMatrixFormat::T16K5,
            ),
            Self::T16306Bpw => (
                MoeMatrixFormat::T16K6,
                MoeMatrixFormat::T16K6,
                MoeMatrixFormat::T16K6,
            ),
            Self::T16356Bpw => (
                MoeMatrixFormat::T16K7,
                MoeMatrixFormat::T16K7,
                MoeMatrixFormat::T16K7,
            ),
            Self::T16406Bpw => (
                MoeMatrixFormat::T16K8,
                MoeMatrixFormat::T16K8,
                MoeMatrixFormat::T16K8,
            ),
            Self::T16225GibAsym => (
                MoeMatrixFormat::T16K6,
                MoeMatrixFormat::T16K6,
                MoeMatrixFormat::T16K7,
            ),
            Self::T16Knapsack102GMac => {
                let idx = if layer_id < 40 { layer_id } else { 39 };
                let (w13, w2) = T16_KNAPSACK_102G_MAC_SCHEDULE[idx];
                (w13, w13, w2)
            }
            Self::T16Knapsack102GMacV2 => {
                let is_k2 = matches!(layer_id, 28..=34 | 37);
                let w13 = if is_k2 {
                    MoeMatrixFormat::T16K2
                } else {
                    MoeMatrixFormat::T16K3
                };
                (w13, w13, MoeMatrixFormat::T16K3)
            }
            Self::T16Knapsack92GPro => {
                let idx = if layer_id < 40 { layer_id } else { 39 };
                let (w13, w2) = T16_KNAPSACK_92G_PRO_SCHEDULE[idx];
                (w13, w13, w2)
            }
            Self::T16Knapsack124G => {
                let idx = if layer_id < 40 { layer_id } else { 39 };
                let (w13, w2) = T16_KNAPSACK_124G_SCHEDULE[idx];
                (w13, w13, w2)
            }
            Self::T16Knapsack137G => {
                let idx = if layer_id < 40 { layer_id } else { 39 };
                let (w13, w2) = T16_KNAPSACK_137G_SCHEDULE[idx];
                (w13, w13, w2)
            }
            Self::T16Knapsack167G => {
                let idx = if layer_id < 40 { layer_id } else { 39 };
                let (w13, w2) = T16_KNAPSACK_167G_SCHEDULE[idx];
                (w13, w13, w2)
            }
            Self::Nvfp4 => (
                MoeMatrixFormat::Nvfp4,
                MoeMatrixFormat::Nvfp4,
                MoeMatrixFormat::Nvfp4,
            ),
        }
    }

    /// Returns `(w1_fmt, w3_fmt, w2_fmt)` for uniform recipes (or front-half default for
    /// layer-varying recipes like [`Self::Spark2xBackHeavy`]).
    #[must_use]
    pub const fn layer_formats(self) -> (MoeMatrixFormat, MoeMatrixFormat, MoeMatrixFormat) {
        self.layer_formats_for_layer(0, 40)
    }
}

/// Options controlling [`pack_dsv41_checkpoint`].
#[derive(Debug, Clone)]
pub struct Dsv41PackOptions {
    /// Target expert quantization recipe.
    pub recipe: Dsv41PackRecipe,
    /// Optional pipeline-parallel stage layer range `[start_layer, end_layer)`.
    ///
    /// - `None`: packs the full checkpoint.
    /// - `Some((0, 20))`: Spark A stage (embed + vision + layers `0..20` + Engram layer symlinks in `0..20`).
    /// - `Some((20, 40))`: Spark B stage (embed + layers `20..40` + norm + head + MTP/DSpark).
    pub stage: Option<(usize, usize)>,
    /// Whether to preserve vision/aligner tensors on stage 0 / full pack (default `true`).
    pub include_vision: bool,
    /// Optional existing packed checkpoint/stage directory to upgrade via delta-only shards.
    ///
    /// When set, ONLY expert matrices whose `(format, group_shift)` differ from `delta_from`'s
    /// `dsv41_quant.json` are re-packed from `src_dir` into standalone
    /// `siphon-delta-{proj}-layer-{l:02}.safetensors` shards; unchanged shards from `delta_from`
    /// are hardlinked (0 extra disk bytes) and `model.safetensors.index.json` + `dsv41_quant.json`
    /// are updated in `dst_dir`.
    pub delta_from: Option<PathBuf>,
    /// Optional matrix filter (`"w1"`, `"w2"`, or `"w3"`) used with `delta_from` to upgrade only
    /// that specific expert projection (e.g. `Some("w2".to_owned())`).
    pub only_matrix: Option<String>,
    /// Hybrid Hessian LDLQ configuration (default disabled for backward compatibility).
    pub ldlq: Dsv41LdlqConfig,
    /// Optional explicit calibration token IDs used when `ldlq.enabled == true`. When `None`,
    /// deterministic fallback token IDs in `0..vocab_size` are generated.
    pub ldlq_tokens: Option<Vec<u32>>,
    /// Optional `T16` bit-width (`K in 2..=8`, `g256`) for quantizing built-in DSpark MTP routed
    /// experts (`mtp.{m}.ffn.experts.{e}.{w1,w2,w3}.*`) into contiguous packed `T16` slabs.
    pub mtp_t16_k: Option<u32>,
    /// Fast MTP-only repack mode for an already-packed checkpoint: hardlinks/reuses all unchanged
    /// backbone shards from `src_dir` and rewrites ONLY `mtp.*` shards using `mtp_t16_k`.
    pub repack_mtp_only: bool,
}

impl Dsv41PackOptions {
    /// Creates options for a full (non-split) pack with the given recipe.
    #[must_use]
    pub const fn full(recipe: Dsv41PackRecipe) -> Self {
        Self {
            recipe,
            stage: None,
            include_vision: true,
            delta_from: None,
            only_matrix: None,
            ldlq: Dsv41LdlqConfig::disabled(),
            ldlq_tokens: None,
            mtp_t16_k: None,
            repack_mtp_only: false,
        }
    }

    /// Creates options for a pipeline stage `[start_layer, end_layer)`.
    #[must_use]
    pub const fn for_stage(recipe: Dsv41PackRecipe, start_layer: usize, end_layer: usize) -> Self {
        Self {
            recipe,
            stage: Some((start_layer, end_layer)),
            include_vision: start_layer == 0,
            delta_from: None,
            only_matrix: None,
            ldlq: Dsv41LdlqConfig::disabled(),
            ldlq_tokens: None,
            mtp_t16_k: None,
            repack_mtp_only: false,
        }
    }

    /// Enables delta-only upgrade relative to an existing packed directory `base_dir`.
    #[must_use]
    pub fn with_delta_from(mut self, base_dir: impl Into<PathBuf>) -> Self {
        self.delta_from = Some(base_dir.into());
        self
    }

    /// Restricts delta-only upgrades to one expert projection (`"w1"`, `"w2"`, or `"w3"`).
    #[must_use]
    pub fn with_only_matrix(mut self, matrix: impl Into<String>) -> Self {
        self.only_matrix = Some(matrix.into());
        self
    }

    /// Configures Hybrid Hessian LDLQ (`0.00 bpw` extra) for packing routed AbsVQ experts.
    #[must_use]
    pub const fn with_ldlq(mut self, ldlq: Dsv41LdlqConfig) -> Self {
        self.ldlq = ldlq;
        self
    }

    /// Sets explicit calibration token IDs used by Hybrid Hessian LDLQ during packing.
    #[must_use]
    pub fn with_ldlq_tokens(mut self, tokens: Vec<u32>) -> Self {
        self.ldlq_tokens = Some(tokens);
        self
    }

    /// Enables `T16` (`K in 2..=8`, `g256`) quantization of built-in DSpark `mtp.*` routed experts.
    #[must_use]
    pub const fn with_mtp_t16_k(mut self, k_bits: u32) -> Self {
        self.mtp_t16_k = Some(k_bits);
        self
    }

    /// Enables fast MTP-only repack mode: reuses/hardlinks all unchanged non-MTP shards from
    /// `src_dir` and rewrites ONLY the `mtp.*` shards using `mtp_t16_k`.
    #[must_use]
    pub const fn with_repack_mtp_only(mut self, enabled: bool) -> Self {
        self.repack_mtp_only = enabled;
        self
    }
}

/// Per-layer MoE quantization descriptor recorded in `dsv41_quant.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Dsv41LayerQuantSpec {
    /// Format of `w1` (`[E, moe_inter, hidden]`).
    pub w1: MoeMatrixFormat,
    /// Format of `w3` (`[E, moe_inter, hidden]`).
    pub w3: MoeMatrixFormat,
    /// Format of `w2` (`[E, hidden, moe_inter]`).
    pub w2: MoeMatrixFormat,
    /// Log2 scale group size (`8` = g256, `4` = block-16 NVFP4).
    pub group_shift: u32,
}

/// Manifest written to `dsv41_quant.json` describing a packed DeepSeek-V4.1 checkpoint (or stage).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Dsv41QuantManifest {
    /// Format version tag (`"siphon-dsv41-v1"`).
    pub format: String,
    /// Recipe identifier (`"spark-2x-3bpw"`, `"spark-2x-2.9bpw"`, or `"nvfp4"`).
    pub recipe: Dsv41PackRecipe,
    /// Default log2 scale group size (`8` for g256 AbsVQ, `4` for NVFP4).
    pub moe_group_shift: u32,
    /// Whether routed MoE weights are packed as contiguous per-layer slabs
    /// (`layers.{L}.ffn.experts.w{1,2,3}.{weight,scale}`).
    pub contiguous_moe_slabs: bool,
    /// Total backbone layers in the full model (`40`).
    pub num_hidden_layers: usize,
    /// Optional stage layer range `[start, end)` contained in this directory (`None` = full model).
    #[serde(default)]
    pub stage: Option<(usize, usize)>,
    /// Per-layer MoE quantization specs keyed by decoder layer index.
    pub layers: BTreeMap<usize, Dsv41LayerQuantSpec>,
    /// Per-MTP-layer MoE quantization specs keyed by MTP index (`0`, `1`, `2`, ...) when
    /// built-in DSpark routed experts (`mtp.{m}.ffn.experts.*`) are packed as contiguous slabs.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub mtp_layers: BTreeMap<usize, Dsv41LayerQuantSpec>,
    /// Engram shard filenames (or paths) keyed by Engram decoder layer index (`1`, `14`).
    #[serde(default)]
    pub engram_shards: BTreeMap<usize, String>,
    /// `T16` lookup-free INT8 trellis state bit-width (`10` when any layer uses `T16`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub t16_state_bits: Option<u32>,
    /// `T16` lookup-free LCG multiplier (`"0x9597"` when any layer uses `T16`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub t16_mul: Option<String>,
    /// MSE-shrinkage output-gain correction mode applied during packing (e.g. `"data-free-var"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_gain_correction: Option<String>,
}

impl Dsv41QuantManifest {
    /// Loads `dsv41_quant.json` from `model_dir`, returning `Ok(None)` if absent.
    pub fn load_optional(model_dir: &Path) -> Result<Option<Self>> {
        let path = model_dir.join(DSV41_MANIFEST_FILENAME);
        if !path.is_file() {
            return Ok(None);
        }
        Self::load(model_dir).map(Some)
    }

    /// Loads and parses `dsv41_quant.json` from `model_dir`.
    pub fn load(model_dir: &Path) -> Result<Self> {
        let path = model_dir.join(DSV41_MANIFEST_FILENAME);
        let text =
            fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
        let parsed: Self =
            serde_json::from_str(&text).with_context(|| format!("parsing {}", path.display()))?;
        ensure!(
            parsed.format == DSV41_MANIFEST_FORMAT,
            "unsupported dsv41 manifest format `{}` (expected `{DSV41_MANIFEST_FORMAT}`)",
            parsed.format
        );
        Ok(parsed)
    }
}

/// Summary returned by [`pack_dsv41_checkpoint`].
#[derive(Debug, Clone)]
pub struct Dsv41PackSummary {
    /// Packing recipe used.
    pub recipe: Dsv41PackRecipe,
    /// Optional stage range `[start, end)`.
    pub stage: Option<(usize, usize)>,
    /// Number of newly written `.safetensors` shards (excluding symlinked Engram shards and reused
    /// base shards in delta mode).
    pub num_shards: usize,
    /// Number of unchanged base shards reused/hardlinked from `delta_from` (`0` for non-delta packs).
    pub num_reused_shards: usize,
    /// Number of symlinked/referenced Engram shards.
    pub num_engram_shards: usize,
    /// Total tensors recorded in `model.safetensors.index.json`.
    pub num_tensors: usize,
    /// Total tensor data bytes newly written across output shards.
    pub total_written_bytes: u64,
    /// Elapsed wall-clock seconds.
    pub elapsed_secs: f64,
}

// ---------------------------------------------------------------------------
// Header-only streaming source checkpoint index (0 mmap, 0 data pre-loaded)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct SrcTensorLoc {
    shard_path: PathBuf,
    dtype: String,
    shape: Vec<usize>,
    abs_offset: u64,
    byte_len: usize,
}

struct StreamingSourceIndex {
    tensors: BTreeMap<String, SrcTensorLoc>,
}

impl StreamingSourceIndex {
    fn open(src_dir: &Path) -> Result<Self> {
        let mut shard_paths: BTreeSet<PathBuf> = BTreeSet::new();
        let index_path = src_dir.join("model.safetensors.index.json");
        if index_path.is_file() {
            let text = fs::read_to_string(&index_path)
                .with_context(|| format!("reading {}", index_path.display()))?;
            let root: Value = serde_json::from_str(&text)
                .with_context(|| format!("parsing {}", index_path.display()))?;
            if let Some(wm) = root.get("weight_map").and_then(Value::as_object) {
                for val in wm.values() {
                    if let Some(fname) = val.as_str() {
                        let p = Path::new(fname);
                        shard_paths.insert(if p.is_absolute() {
                            p.to_path_buf()
                        } else {
                            src_dir.join(fname)
                        });
                    }
                }
            }
        }
        if shard_paths.is_empty() {
            for entry in
                fs::read_dir(src_dir).with_context(|| format!("listing {}", src_dir.display()))?
            {
                let path = entry?.path();
                if path.extension().is_some_and(|e| e == "safetensors") {
                    shard_paths.insert(path);
                }
            }
        }
        ensure!(
            !shard_paths.is_empty(),
            "no .safetensors files found in {}",
            src_dir.display()
        );

        let mut tensors = BTreeMap::new();
        for path in shard_paths {
            let (header, data_base) = read_safetensors_header_json(&path)?;
            for (name, val) in header {
                if name == "__metadata__" {
                    continue;
                }
                let obj = val.as_object().ok_or_else(|| {
                    anyhow::anyhow!("invalid header entry `{name}` in {}", path.display())
                })?;
                let dtype = obj
                    .get("dtype")
                    .and_then(Value::as_str)
                    .ok_or_else(|| anyhow::anyhow!("missing dtype for `{name}`"))?
                    .to_owned();
                let shape: Vec<usize> = obj
                    .get("shape")
                    .and_then(Value::as_array)
                    .ok_or_else(|| anyhow::anyhow!("missing shape for `{name}`"))?
                    .iter()
                    .map(|v| {
                        v.as_u64()
                            .and_then(|u| usize::try_from(u).ok())
                            .ok_or_else(|| anyhow::anyhow!("invalid shape dim for `{name}`"))
                    })
                    .collect::<Result<_>>()?;
                let offsets = obj
                    .get("data_offsets")
                    .and_then(Value::as_array)
                    .filter(|a| a.len() == 2)
                    .ok_or_else(|| anyhow::anyhow!("missing data_offsets for `{name}`"))?;
                let start = offsets[0]
                    .as_u64()
                    .ok_or_else(|| anyhow::anyhow!("invalid start offset for `{name}`"))?;
                let end = offsets[1]
                    .as_u64()
                    .ok_or_else(|| anyhow::anyhow!("invalid end offset for `{name}`"))?;
                ensure!(end >= start, "invalid offsets for `{name}`");
                let loc = SrcTensorLoc {
                    shard_path: path.clone(),
                    dtype,
                    shape,
                    abs_offset: data_base + start,
                    byte_len: usize::try_from(end - start)?,
                };
                if tensors.insert(name.clone(), loc).is_some() {
                    bail!("duplicate tensor `{name}` across source shards");
                }
            }
        }
        Ok(Self { tensors })
    }
}

/// Short-lived handle cache opened per layer / per group and dropped immediately after flushing.
struct ShardReaderPool {
    files: HashMap<PathBuf, File>,
}

impl ShardReaderPool {
    fn new() -> Self {
        Self {
            files: HashMap::new(),
        }
    }

    fn read_tensor_bytes(&mut self, loc: &SrcTensorLoc) -> Result<Vec<u8>> {
        let mut buf = vec![0u8; loc.byte_len];
        self.read_tensor_into(loc, &mut buf)?;
        Ok(buf)
    }

    fn read_tensor_into(&mut self, loc: &SrcTensorLoc, dst: &mut [u8]) -> Result<()> {
        ensure!(dst.len() == loc.byte_len);
        let file = match self.files.entry(loc.shard_path.clone()) {
            std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::hash_map::Entry::Vacant(e) => {
                let f = File::open(&loc.shard_path)
                    .with_context(|| format!("opening {}", loc.shard_path.display()))?;
                e.insert(f)
            }
        };
        file.seek(SeekFrom::Start(loc.abs_offset))?;
        file.read_exact(dst)?;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Output Safetensors Shard Writer
// ---------------------------------------------------------------------------

struct PendingTensor {
    name: String,
    dtype: String,
    shape: Vec<usize>,
    data: Vec<u8>,
}

#[derive(Serialize)]
struct HeaderEntry<'a> {
    dtype: &'a str,
    shape: &'a [usize],
    data_offsets: [usize; 2],
}

#[derive(Serialize)]
struct IndexFile {
    metadata: IndexMetadata,
    weight_map: BTreeMap<String, String>,
}

#[derive(Serialize)]
struct IndexMetadata {
    total_size: u64,
}

struct StreamingShardWriter {
    dst_dir: PathBuf,
    pending: Vec<PendingTensor>,
    pending_bytes: usize,
    written_shards: Vec<(String, Vec<String>)>,
    external_weight_map: BTreeMap<String, String>,
    total_written_bytes: u64,
    total_tensors: usize,
}

impl StreamingShardWriter {
    fn new(dst_dir: &Path) -> Result<Self> {
        fs::create_dir_all(dst_dir)
            .with_context(|| format!("creating output directory {}", dst_dir.display()))?;
        Ok(Self {
            dst_dir: dst_dir.to_path_buf(),
            pending: Vec::new(),
            pending_bytes: 0,
            written_shards: Vec::new(),
            external_weight_map: BTreeMap::new(),
            total_written_bytes: 0,
            total_tensors: 0,
        })
    }

    fn push(&mut self, name: String, dtype: String, shape: Vec<usize>, data: Vec<u8>) {
        self.pending_bytes += data.len();
        self.pending.push(PendingTensor {
            name,
            dtype,
            shape,
            data,
        });
    }

    fn push_with_limit(
        &mut self,
        name: String,
        dtype: String,
        shape: Vec<usize>,
        data: Vec<u8>,
        max_bytes: usize,
    ) -> Result<()> {
        if !self.pending.is_empty() && self.pending_bytes + data.len() > max_bytes {
            self.flush_shard()?;
        }
        self.push(name, dtype, shape, data);
        Ok(())
    }

    fn register_external(&mut self, tensor_name: String, shard_filename: String) {
        self.external_weight_map.insert(tensor_name, shard_filename);
        self.total_tensors += 1;
    }

    fn flush_shard(&mut self) -> Result<()> {
        if self.pending.is_empty() {
            return Ok(());
        }
        let shard_idx = self.written_shards.len() + 1;
        let tmp_name = format!("shard-{shard_idx:05}.tmp.safetensors");
        let tmp_path = self.dst_dir.join(&tmp_name);

        let mut header_map = serde_json::Map::new();
        let mut meta = serde_json::Map::new();
        meta.insert("format".to_owned(), Value::String("pt".to_owned()));
        header_map.insert("__metadata__".to_owned(), Value::Object(meta));

        let mut offset = 0usize;
        let mut names = Vec::with_capacity(self.pending.len());
        for t in &self.pending {
            let end = offset + t.data.len();
            let entry = HeaderEntry {
                dtype: &t.dtype,
                shape: &t.shape,
                data_offsets: [offset, end],
            };
            header_map.insert(t.name.clone(), serde_json::to_value(entry)?);
            names.push(t.name.clone());
            offset = end;
        }
        let mut header_bytes = serde_json::to_vec(&Value::Object(header_map))?;
        while !header_bytes.len().is_multiple_of(8) {
            header_bytes.push(b' ');
        }

        let file = File::create(&tmp_path)
            .with_context(|| format!("creating shard {}", tmp_path.display()))?;
        let mut w = BufWriter::with_capacity(8 * 1024 * 1024, file);
        let hlen = u64::try_from(header_bytes.len())?;
        w.write_all(&hlen.to_le_bytes())?;
        w.write_all(&header_bytes)?;
        for t in &self.pending {
            w.write_all(&t.data)?;
        }
        w.flush()?;

        self.total_written_bytes += u64::try_from(offset)?;
        self.total_tensors += self.pending.len();
        self.written_shards.push((tmp_name, names));
        self.pending.clear();
        self.pending_bytes = 0;
        Ok(())
    }

    fn finish(mut self) -> Result<(usize, usize, u64)> {
        self.flush_shard()?;
        let n = self.written_shards.len();
        let mut weight_map = self.external_weight_map;
        for (i, (tmp_name, names)) in self.written_shards.into_iter().enumerate() {
            let final_name = format!("model-{:05}-of-{n:05}.safetensors", i + 1);
            fs::rename(self.dst_dir.join(&tmp_name), self.dst_dir.join(&final_name))?;
            for name in names {
                weight_map.insert(name, final_name.clone());
            }
        }
        let index = IndexFile {
            metadata: IndexMetadata {
                total_size: self.total_written_bytes,
            },
            weight_map,
        };
        let index_json = serde_json::to_string_pretty(&index)?;
        fs::write(
            self.dst_dir.join("model.safetensors.index.json"),
            index_json,
        )?;
        Ok((n, self.total_tensors, self.total_written_bytes))
    }
}

// ---------------------------------------------------------------------------
// Tensor classification & layer packing helpers
// ---------------------------------------------------------------------------

fn parse_layer_index(name: &str) -> Option<(usize, &str)> {
    let rest = name.strip_prefix("layers.")?;
    let dot = rest.find('.')?;
    let idx: usize = rest[..dot].parse().ok()?;
    Some((idx, &rest[dot + 1..]))
}

fn parse_mtp_index(name: &str) -> Option<(usize, &str)> {
    let rest = name.strip_prefix("mtp.")?;
    let dot = rest.find('.')?;
    let idx: usize = rest[..dot].parse().ok()?;
    Some((idx, &rest[dot + 1..]))
}

fn t16_format_from_k(k_bits: u32) -> Result<MoeMatrixFormat> {
    match k_bits {
        2 => Ok(MoeMatrixFormat::T16K2),
        3 => Ok(MoeMatrixFormat::T16K3),
        4 => Ok(MoeMatrixFormat::T16K4),
        5 => Ok(MoeMatrixFormat::T16K5),
        6 => Ok(MoeMatrixFormat::T16K6),
        7 => Ok(MoeMatrixFormat::T16K7),
        8 => Ok(MoeMatrixFormat::T16K8),
        other => bail!("invalid --mtp-t16 K={other} (expected 2..=8)"),
    }
}

fn resolve_mtp_t16_ldlq_cfg(base: &Dsv41LdlqConfig) -> Dsv41LdlqConfig {
    let gain = match base.output_gain {
        OutputGainMode::Off | OutputGainMode::HessianVar => OutputGainMode::DataFreeVar,
        OutputGainMode::Hessian => OutputGainMode::DataFree,
        other => other,
    };
    Dsv41LdlqConfig::disabled().with_output_gain(gain)
}

type ExpertKeyMap = BTreeMap<(usize, String, String), String>;

struct PartitionedMtpKeys {
    non_expert: BTreeMap<usize, Vec<String>>,
    experts: BTreeMap<usize, ExpertKeyMap>,
    other: Vec<String>,
}

fn partition_mtp_keys(mtp_keys: &[String]) -> PartitionedMtpKeys {
    let mut non_expert: BTreeMap<usize, Vec<String>> = BTreeMap::new();
    let mut experts: BTreeMap<usize, ExpertKeyMap> = BTreeMap::new();
    let mut other: Vec<String> = Vec::new();
    for name in mtp_keys {
        if let Some((m, sub)) = parse_mtp_index(name) {
            if let Some((e, proj, suf)) = parse_expert_subpath(sub) {
                experts
                    .entry(m)
                    .or_default()
                    .insert((e, proj.to_owned(), suf.to_owned()), name.clone());
            } else {
                non_expert.entry(m).or_default().push(name.clone());
            }
        } else {
            other.push(name.clone());
        }
    }
    PartitionedMtpKeys {
        non_expert,
        experts,
        other,
    }
}

/// Parses `ffn.experts.<E>.w{1,2,3}.<suffix>` returning `(expert_idx, proj, suffix)`.
fn parse_expert_subpath(subpath: &str) -> Option<(usize, &str, &str)> {
    let rest = subpath.strip_prefix("ffn.experts.")?;
    let dot1 = rest.find('.')?;
    let expert_idx: usize = rest[..dot1].parse().ok()?;
    let after_e = &rest[dot1 + 1..];
    let dot2 = after_e.find('.')?;
    let proj = &after_e[..dot2];
    if !matches!(proj, "w1" | "w2" | "w3") {
        return None;
    }
    Some((expert_idx, proj, &after_e[dot2 + 1..]))
}

fn read_config_layer_count(src_dir: &Path, discovered_max_layer: Option<usize>) -> Result<usize> {
    let cfg_path = src_dir.join("config.json");
    if cfg_path.is_file() {
        let text = fs::read_to_string(&cfg_path)
            .with_context(|| format!("reading {}", cfg_path.display()))?;
        let root: Value = serde_json::from_str(&text)
            .with_context(|| format!("parsing {}", cfg_path.display()))?;
        let inner = root.get("text_config").unwrap_or(&root);
        if let Some(n) = inner
            .get("num_hidden_layers")
            .or_else(|| root.get("num_hidden_layers"))
            .and_then(Value::as_u64)
        {
            return Ok(usize::try_from(n)?);
        }
    }
    discovered_max_layer.map(|m| m + 1).ok_or_else(|| {
        anyhow::anyhow!(
            "cannot determine num_hidden_layers from {}",
            src_dir.display()
        )
    })
}

fn copy_metadata_assets(src_dir: &Path, dst_dir: &Path) -> Result<()> {
    const FILES: &[&str] = &[
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "generation_config.json",
        "chat_template.jinja",
        "preprocessor_config.json",
        "processor_config.json",
        "vocab.json",
        "merges.txt",
        "engram_token_map.bin",
    ];
    for fname in FILES {
        let src = src_dir.join(fname);
        if src.is_file() {
            fs::copy(&src, dst_dir.join(fname))
                .with_context(|| format!("copying {} to {}", src.display(), dst_dir.display()))?;
        }
    }
    Ok(())
}

fn link_engram_shard(src_shard: &Path, dst_dir: &Path, layer_id: usize) -> String {
    let canonical = fs::canonicalize(src_shard).unwrap_or_else(|_| src_shard.to_path_buf());
    let link_name = format!("engram-layer-{layer_id}.safetensors");
    let link_path = dst_dir.join(&link_name);
    if link_path.exists() || link_path.symlink_metadata().is_ok() {
        let _ = fs::remove_file(&link_path);
    }
    #[cfg(unix)]
    {
        if std::os::unix::fs::symlink(&canonical, &link_path).is_ok() {
            return link_name;
        }
    }
    canonical.to_string_lossy().into_owned()
}

fn write_pending_to_shard_path(
    path: &Path,
    pending: &[PendingTensor],
) -> Result<(Vec<String>, u64)> {
    let mut header_map = serde_json::Map::new();
    let mut meta = serde_json::Map::new();
    meta.insert("format".to_owned(), Value::String("pt".to_owned()));
    header_map.insert("__metadata__".to_owned(), Value::Object(meta));

    let mut offset = 0usize;
    let mut names = Vec::with_capacity(pending.len());
    for t in pending {
        let end = offset + t.data.len();
        let entry = HeaderEntry {
            dtype: &t.dtype,
            shape: &t.shape,
            data_offsets: [offset, end],
        };
        header_map.insert(t.name.clone(), serde_json::to_value(entry)?);
        names.push(t.name.clone());
        offset = end;
    }
    let mut header_bytes = serde_json::to_vec(&Value::Object(header_map))?;
    while !header_bytes.len().is_multiple_of(8) {
        header_bytes.push(b' ');
    }

    let file = File::create(path).with_context(|| format!("creating shard {}", path.display()))?;
    let mut w = BufWriter::with_capacity(8 * 1024 * 1024, file);
    let hlen = u64::try_from(header_bytes.len())?;
    w.write_all(&hlen.to_le_bytes())?;
    w.write_all(&header_bytes)?;
    for t in pending {
        w.write_all(&t.data)?;
    }
    w.flush()?;

    Ok((names, u64::try_from(offset)?))
}

fn hardlink_or_symlink_shard(src_path: &Path, dst_path: &Path) -> Result<()> {
    if dst_path.exists() || dst_path.symlink_metadata().is_ok() {
        let _ = fs::remove_file(dst_path);
    }
    // Preserve symlinked Engram shards as symlinks rather than dereferencing.
    if let Ok(meta) = fs::symlink_metadata(src_path)
        && meta.file_type().is_symlink()
    {
        let target = fs::read_link(src_path)?;
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&target, dst_path).with_context(|| {
                format!("symlinking {} -> {}", dst_path.display(), target.display())
            })?;
            return Ok(());
        }
    }
    if fs::hard_link(src_path, dst_path).is_ok() {
        return Ok(());
    }
    #[cfg(unix)]
    {
        let canonical = fs::canonicalize(src_path).unwrap_or_else(|_| src_path.to_path_buf());
        if std::os::unix::fs::symlink(&canonical, dst_path).is_ok() {
            return Ok(());
        }
    }
    fs::copy(src_path, dst_path)
        .with_context(|| format!("copying {} -> {}", src_path.display(), dst_path.display()))?;
    Ok(())
}

/// Packs a DeepSeek-V4.1-Flash ModelOpt NVFP4 checkpoint into an AbsVQ (`3.0625` / `2.9` bpw)
/// or contiguous NVFP4 directory, optionally split into a pipeline stage `Some((start, end))`.
///
/// When `opts.delta_from` is set, runs in **delta-only upgrade mode**: only expert matrices whose
/// quantization format changed relative to `opts.delta_from` are re-packed from `src_dir` into
/// standalone `siphon-delta-{proj}-layer-{l:02}.safetensors` shards, while unchanged shards are
/// hardlinked with zero extra disk writes.
///
/// Streams one decoder layer at a time so peak host RAM stays well below `16 GB` even on the
/// full 40-layer, 384-expert checkpoint, while preserving all dense FP8-32×32-UE8M0, BF16,
/// mHC, compressor/indexer, shared expert, and MTP/DSpark weights 100% untouched.
fn resolve_pack_ldlq_tokens(src_dir: &Path, opts: &Dsv41PackOptions) -> Result<Vec<u32>> {
    let cap = opts.ldlq.cal_tokens.max(2);
    if let Some(ref toks) = opts.ldlq_tokens
        && !toks.is_empty()
    {
        let mut out = toks.clone();
        out.truncate(cap);
        return Ok(out);
    }
    let vocab = Dsv41Config::from_dir(src_dir)?.vocab_size.max(4);
    let mut state = 0x51a0_ca1b_u64;
    let mut out = Vec::with_capacity(cap);
    for _ in 0..cap {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        out.push(((state >> 32) as usize % vocab) as u32);
    }
    Ok(out)
}

#[expect(
    clippy::too_many_lines,
    reason = "streams embed/vision, per-layer MoE quantization, head/MTP, engram symlinks, and manifest generation"
)]
pub fn pack_dsv41_checkpoint(
    src_dir: &Path,
    dst_dir: &Path,
    opts: &Dsv41PackOptions,
) -> Result<Dsv41PackSummary> {
    if opts.repack_mtp_only {
        ensure!(
            opts.delta_from.is_none(),
            "--repack-mtp-only cannot be combined with --delta-from"
        );
        return pack_dsv41_repack_mtp_only(src_dir, dst_dir, opts);
    }
    if let Some(ref base_dir) = opts.delta_from {
        return pack_dsv41_delta(src_dir, base_dir, dst_dir, opts);
    }
    let mtp_t16_fmt = opts.mtp_t16_k.map(t16_format_from_k).transpose()?;
    let t0 = Instant::now();
    let src_index = StreamingSourceIndex::open(src_dir)?;

    // Classify every source tensor without reading any tensor payload bytes.
    let mut embed_keys: Vec<String> = Vec::new();
    let mut vision_keys: Vec<String> = Vec::new();
    let mut head_keys: Vec<String> = Vec::new();
    let mut mtp_keys: Vec<String> = Vec::new();
    let mut engram_keys_by_layer: BTreeMap<usize, Vec<String>> = BTreeMap::new();
    let mut layer_non_expert: BTreeMap<usize, Vec<String>> = BTreeMap::new();
    let mut layer_experts: BTreeMap<usize, BTreeMap<(usize, String, String), String>> =
        BTreeMap::new();
    let mut max_layer: Option<usize> = None;

    for name in src_index.tensors.keys() {
        if name == "embed.weight"
            || name == "image_start"
            || name == "image_end"
            || name == "image_newline"
        {
            embed_keys.push(name.clone());
        } else if name.starts_with("vision.") || name.starts_with("aligner.") {
            vision_keys.push(name.clone());
        } else if name == "head.weight" || name == "norm.weight" {
            head_keys.push(name.clone());
        } else if name.starts_with("mtp.") {
            mtp_keys.push(name.clone());
        } else if let Some((l, sub)) = parse_layer_index(name) {
            max_layer = Some(max_layer.map_or(l, |m| m.max(l)));
            if sub.starts_with("engram.") {
                engram_keys_by_layer
                    .entry(l)
                    .or_default()
                    .push(name.clone());
            } else if let Some((e, proj, suf)) = parse_expert_subpath(sub) {
                layer_experts
                    .entry(l)
                    .or_default()
                    .insert((e, proj.to_owned(), suf.to_owned()), name.clone());
            } else {
                layer_non_expert.entry(l).or_default().push(name.clone());
            }
        } else {
            // Preserve unknown top-level metadata/tensors verbatim in stage 0 / full pack.
            embed_keys.push(name.clone());
        }
    }

    let num_hidden_layers = read_config_layer_count(src_dir, max_layer)?;
    let (stage_start, stage_end) = match opts.stage {
        None => (0, num_hidden_layers),
        Some((s, e)) => {
            ensure!(
                s < e && e <= num_hidden_layers,
                "invalid stage range ({s}, {e}) for num_hidden_layers={num_hidden_layers}"
            );
            (s, e)
        }
    };
    let is_first_stage = stage_start == 0;
    let is_last_stage = stage_end == num_hidden_layers;

    let mut writer = StreamingShardWriter::new(dst_dir)?;

    // Helper to copy a group of untouched tensors and flush.
    let copy_group = |keys: &[String], writer: &mut StreamingShardWriter| -> Result<()> {
        if keys.is_empty() {
            return Ok(());
        }
        let mut pool = ShardReaderPool::new();
        for name in keys {
            let loc = &src_index.tensors[name];
            let data = pool.read_tensor_bytes(loc)?;
            writer.push_with_limit(
                name.clone(),
                loc.dtype.clone(),
                loc.shape.clone(),
                data,
                MAX_MISC_SHARD_BYTES,
            )?;
        }
        writer.flush_shard()?;
        Ok(())
    };

    // 1. Embed (included on first stage AND last stage so Stage 1 DSpark/DFly-2 has local embed!)
    if is_first_stage {
        copy_group(&embed_keys, &mut writer)?;
        if opts.include_vision {
            copy_group(&vision_keys, &mut writer)?;
        }
    } else if is_last_stage {
        let embed_only: Vec<String> = embed_keys
            .iter()
            .filter(|k| k.as_str() == "embed.weight")
            .cloned()
            .collect();
        copy_group(&embed_only, &mut writer)?;
    }

    // 2. Stream each selected backbone layer one shard at a time.
    let group_shift = opts.recipe.group_shift();
    let want_distill = opts.ldlq.scale_distill != crate::dsv41_scale_distill::ScaleDistillMode::Off;
    let mut cal_streamer = if (opts.ldlq.enabled || want_distill)
        && opts.recipe != Dsv41PackRecipe::Nvfp4
    {
        let cal_tokens = resolve_pack_ldlq_tokens(src_dir, opts)?;
        eprintln!(
            "[pack] Calibration streamer enabled (ldlq={}, scale_distill={}, damp={:.2}, cal_tokens={}, min_expert_tokens={})",
            opts.ldlq.enabled,
            opts.ldlq.scale_distill.as_str(),
            opts.ldlq.damp,
            cal_tokens.len(),
            opts.ldlq.min_expert_tokens
        );
        Some(Dsv41CalibStreamer::open(
            src_dir,
            &cal_tokens,
            64 * 1024 * 1024,
        )?)
    } else {
        None
    };
    let gpu_packer: Option<GpuAbsVqPacker> = if opts.recipe == Dsv41PackRecipe::Nvfp4
        && mtp_t16_fmt.is_none()
    {
        None
    } else {
        #[cfg(any(target_os = "linux", target_os = "windows"))]
        {
            match GpuAbsVqPacker::new(0) {
                Ok(p) => {
                    eprintln!(
                        "[pack] using CUDA GPU canonical AbsVQ quantizer (laminar_quant_nvfp4_to_absvq* + laminar_ldlq_*)"
                    );
                    Some(p)
                }
                Err(err) => {
                    eprintln!(
                        "[pack] CUDA GPU AbsVQ quantizer unavailable ({err:#}); falling back to CPU"
                    );
                    None
                }
            }
        }
        #[cfg(not(any(target_os = "linux", target_os = "windows")))]
        {
            None
        }
    };
    let mut manifest_layers = BTreeMap::new();
    let total_stage_layers = stage_end - stage_start;
    let layer_loop_t0 = Instant::now();

    for (done_idx, l) in (stage_start..stage_end).enumerate() {
        let layer_t0 = Instant::now();
        let (w1_fmt, w3_fmt, w2_fmt) = opts.recipe.layer_formats_for_layer(l, num_hidden_layers);
        let (ldlq_factors, distill_ctx) = if let Some(ref mut streamer) = cal_streamer {
            streamer.collect_layer_with_distill(l, &opts.ldlq, want_distill)?
        } else {
            (None, None)
        };
        let mut pool = ShardReaderPool::new();

        // 2a. Copy all dense BF16 norms, mHC, gate, compressor/indexer untouched, and optionally
        //     pack eligible dense projections (`wq_b`, `wo_a`, `wo_b`, `shared_experts.{w1,w2,w3}`)
        //     to native ModelOpt NVFP4 (`4.50 bpw`) when `opts.recipe.quantizes_dense_nvfp4()`.
        if let Some(non_exp) = layer_non_expert.get(&l) {
            let quant_dense_nvfp4 = opts.recipe.quantizes_dense_nvfp4();
            let mut skipped_scales: std::collections::BTreeSet<String> =
                std::collections::BTreeSet::new();
            let is_dense_nvfp4_target = |weight_key: &str| -> bool {
                weight_key.ends_with(".attn.wq_b.weight")
                    || weight_key.ends_with(".attn.wo_a.weight")
                    || weight_key.ends_with(".attn.wo_b.weight")
                    || weight_key.ends_with(".ffn.shared_experts.w1.weight")
                    || weight_key.ends_with(".ffn.shared_experts.w2.weight")
                    || weight_key.ends_with(".ffn.shared_experts.w3.weight")
            };
            if quant_dense_nvfp4 {
                for name in non_exp {
                    if !is_dense_nvfp4_target(name) {
                        continue;
                    }
                    let prefix = name.trim_end_matches(".weight");
                    let scale_key = format!("{prefix}.scale");
                    let w_loc = &src_index.tensors[name];
                    if w_loc.shape.len() != 2 || !w_loc.shape[1].is_multiple_of(16) {
                        continue;
                    }
                    let out_dim = w_loc.shape[0];
                    let in_dim = w_loc.shape[1];
                    let w_bytes = pool.read_tensor_bytes(w_loc)?;
                    let lin = match w_loc.dtype.as_str() {
                        "F8_E4M3" | "U8" if src_index.tensors.contains_key(&scale_key) => {
                            let s_bytes = pool.read_tensor_bytes(&src_index.tensors[&scale_key])?;
                            skipped_scales.insert(scale_key);
                            crate::dsv41::Dsv41LinearWeight::Fp8B32Ue8m0 {
                                weight: w_bytes,
                                scale: s_bytes,
                                out_dim,
                                in_dim,
                            }
                        }
                        "BF16" => crate::dsv41::Dsv41LinearWeight::Bf16 {
                            data: w_bytes
                                .as_chunks::<2>()
                                .0
                                .iter()
                                .map(|c| u16::from_le_bytes(*c))
                                .collect(),
                            out_dim,
                            in_dim,
                        },
                        "F32" => crate::dsv41::Dsv41LinearWeight::Fp32 {
                            data: w_bytes
                                .as_chunks::<4>()
                                .0
                                .iter()
                                .map(|c| f32::from_le_bytes(*c))
                                .collect(),
                            out_dim,
                            in_dim,
                        },
                        _ => continue,
                    };
                    let packed = crate::dsv41_eval::quantize_linear_to_nvfp4(&lin)?;
                    if let crate::dsv41::Dsv41LinearWeight::Nvfp4 {
                        weight,
                        scale,
                        gs2,
                        out_dim,
                        in_dim,
                    } = packed
                    {
                        writer.push(
                            format!("{prefix}.weight"),
                            "U8".to_owned(),
                            vec![out_dim, in_dim / 2],
                            weight,
                        );
                        writer.push(
                            format!("{prefix}.weight_scale"),
                            "F8_E4M3".to_owned(),
                            vec![out_dim, in_dim / 16],
                            scale,
                        );
                        writer.push(
                            format!("{prefix}.weight_scale_2"),
                            "F32".to_owned(),
                            vec![1],
                            gs2.to_le_bytes().to_vec(),
                        );
                        skipped_scales.insert(name.clone());
                    }
                }
            }
            for name in non_exp {
                if skipped_scales.contains(name) {
                    continue;
                }
                let loc = &src_index.tensors[name];
                let data = pool.read_tensor_bytes(loc)?;
                writer.push(name.clone(), loc.dtype.clone(), loc.shape.clone(), data);
            }
        }

        // 2b. Quantize or repack routed NVFP4 experts into contiguous per-layer slabs.
        if let Some(exp_map) = layer_experts.get(&l) {
            let n_experts = exp_map
                .keys()
                .map(|(e, _, _)| *e)
                .max()
                .map_or(0, |m| m + 1);
            ensure!(n_experts > 0, "layer {l}: no routed experts found");

            if let Some(dctx) = distill_ctx {
                let mut q1 = pack_layer_expert_proj_to_weight(
                    l,
                    "w1",
                    n_experts,
                    w1_fmt,
                    group_shift,
                    exp_map,
                    &src_index,
                    &mut pool,
                    gpu_packer.as_ref(),
                    ldlq_factors.as_ref(),
                    &opts.ldlq,
                )?;
                let mut q3 = pack_layer_expert_proj_to_weight(
                    l,
                    "w3",
                    n_experts,
                    w3_fmt,
                    group_shift,
                    exp_map,
                    &src_index,
                    &mut pool,
                    gpu_packer.as_ref(),
                    ldlq_factors.as_ref(),
                    &opts.ldlq,
                )?;
                let mut q2 = pack_layer_expert_proj_to_weight(
                    l,
                    "w2",
                    n_experts,
                    w2_fmt,
                    group_shift,
                    exp_map,
                    &src_index,
                    &mut pool,
                    gpu_packer.as_ref(),
                    ldlq_factors.as_ref(),
                    &opts.ldlq,
                )?;
                let _ = crate::dsv41_scale_distill::distill_layer_moe_scales(
                    &dctx.cfg,
                    l,
                    &dctx.raw_ffn,
                    &mut q1,
                    &mut q3,
                    &mut q2,
                    &dctx.x_in,
                    dctx.seq_len,
                    opts.ldlq.scale_distill,
                    None,
                )?;
                for (proj, ew) in [("w1", q1), ("w3", q3), ("w2", q2)] {
                    push_expert_weight_to_writer(
                        &format!("layers.{l}.ffn"),
                        proj,
                        ew,
                        &mut writer,
                    )?;
                }
            } else {
                for (proj, target_fmt) in [("w1", w1_fmt), ("w3", w3_fmt), ("w2", w2_fmt)] {
                    pack_layer_expert_proj(
                        l,
                        proj,
                        n_experts,
                        target_fmt,
                        group_shift,
                        exp_map,
                        &src_index,
                        &mut pool,
                        &mut writer,
                        gpu_packer.as_ref(),
                        ldlq_factors.as_ref(),
                        &opts.ldlq,
                    )?;
                }
            }

            manifest_layers.insert(
                l,
                Dsv41LayerQuantSpec {
                    w1: w1_fmt,
                    w3: w3_fmt,
                    w2: w2_fmt,
                    group_shift,
                },
            );
        }

        // Flush ONE output shard per decoder layer and immediately release RAM + file handles.
        writer.flush_shard()?;

        let layer_dt = layer_t0.elapsed().as_secs_f64();
        let completed = done_idx + 1;
        let rem_layers = total_stage_layers - completed;
        let avg_per_layer = layer_loop_t0.elapsed().as_secs_f64() / (completed as f64);
        let est_rem_min = (avg_per_layer * (rem_layers as f64)) / 60.0;
        eprintln!(
            "[pack] layer {completed}/{total_stage_layers} (L{l}) done in {layer_dt:.1}s (est remaining {est_rem_min:.1}m)"
        );
    }

    // 3. Head + final norm + MTP/DSpark (included on last stage / full pack; optionally quantizes
    //    `mtp.{m}.ffn.experts.*` to T16 K=2..=8 while preserving all non-expert MTP weights).
    let mut manifest_mtp_layers = BTreeMap::new();
    if is_last_stage {
        copy_group(&head_keys, &mut writer)?;
        if let Some(mtp_fmt) = mtp_t16_fmt
            && !mtp_keys.is_empty()
        {
            let PartitionedMtpKeys {
                non_expert: mtp_non_expert,
                experts: mtp_experts,
                other: mtp_other,
            } = partition_mtp_keys(&mtp_keys);
            copy_group(&mtp_other, &mut writer)?;
            let mtp_ldlq_cfg = resolve_mtp_t16_ldlq_cfg(&opts.ldlq);
            let mtp_indices: BTreeSet<usize> = mtp_non_expert
                .keys()
                .chain(mtp_experts.keys())
                .copied()
                .collect();
            for m in mtp_indices {
                let m_t0 = Instant::now();
                let packed = pack_mtp_layer_into_writer(
                    m,
                    mtp_fmt,
                    mtp_non_expert.get(&m).map_or(&[], Vec::as_slice),
                    mtp_experts.get(&m),
                    &src_index,
                    &mut writer,
                    gpu_packer.as_ref(),
                    &mtp_ldlq_cfg,
                )?;
                if packed {
                    manifest_mtp_layers.insert(
                        m,
                        Dsv41LayerQuantSpec {
                            w1: mtp_fmt,
                            w3: mtp_fmt,
                            w2: mtp_fmt,
                            group_shift: 8,
                        },
                    );
                }
                writer.flush_shard()?;
                eprintln!(
                    "[pack] mtp.{m} -> {mtp_fmt:?} done in {:.1}s",
                    m_t0.elapsed().as_secs_f64()
                );
            }
        } else {
            copy_group(&mtp_keys, &mut writer)?;
        }
    }

    // 4. Engram shards (0-byte symlink/reference for every Engram layer within stage_start..stage_end).
    let mut engram_shards = BTreeMap::new();
    for (&l, keys) in &engram_keys_by_layer {
        if l < stage_start || l >= stage_end {
            continue;
        }
        let first_loc = &src_index.tensors[&keys[0]];
        let all_same_shard = keys
            .iter()
            .all(|k| src_index.tensors[k].shard_path == first_loc.shard_path);
        ensure!(
            all_same_shard,
            "layer {l} engram tensors span multiple source shards; expected one dedicated shard"
        );
        let shard_ref = link_engram_shard(&first_loc.shard_path, dst_dir, l);
        for k in keys {
            writer.register_external(k.clone(), shard_ref.clone());
        }
        engram_shards.insert(l, shard_ref);
    }

    let (num_shards, num_tensors, total_written_bytes) = writer.finish()?;

    // 5. Write `dsv41_quant.json` manifest and copy `config.json` / `tokenizer*`.
    let has_t16 = manifest_layers
        .values()
        .chain(manifest_mtp_layers.values())
        .any(|s| s.w1.is_t16() || s.w3.is_t16() || s.w2.is_t16());
    let output_gain_correction = (opts.ldlq.output_gain != OutputGainMode::Off)
        .then(|| opts.ldlq.output_gain.as_str().to_owned());
    let manifest = Dsv41QuantManifest {
        format: DSV41_MANIFEST_FORMAT.to_owned(),
        recipe: opts.recipe,
        moe_group_shift: group_shift,
        contiguous_moe_slabs: true,
        num_hidden_layers,
        stage: opts.stage,
        layers: manifest_layers,
        mtp_layers: manifest_mtp_layers,
        engram_shards,
        t16_state_bits: has_t16.then_some(10),
        t16_mul: has_t16.then(|| "0x9597".to_owned()),
        output_gain_correction,
    };
    let manifest_json = serde_json::to_string_pretty(&manifest)?;
    fs::write(dst_dir.join(DSV41_MANIFEST_FILENAME), manifest_json)?;
    copy_metadata_assets(src_dir, dst_dir)?;

    Ok(Dsv41PackSummary {
        recipe: opts.recipe,
        stage: opts.stage,
        num_shards,
        num_reused_shards: 0,
        num_engram_shards: manifest.engram_shards.len(),
        num_tensors,
        total_written_bytes,
        elapsed_secs: t0.elapsed().as_secs_f64(),
    })
}

/// Delta-only checkpoint/stage upgrade: re-packs ONLY changed routed-expert projections from
/// `src_dir` into `siphon-delta-{proj}-layer-{l:02}.safetensors` shards (whose prefix `'s' > 'm'`
/// ensures `SafetensorsShardIndex::open` deterministically overrides superseded tensors inside
/// unchanged `model-*.safetensors` shards), hardlinks unchanged shards from `base_dir` to
/// `dst_dir`, and writes updated `model.safetensors.index.json` + `dsv41_quant.json`.
#[expect(
    clippy::too_many_lines,
    reason = "diffs base manifest against target recipe, packs only changed (layer, proj) slabs into delta shards, hardlinks unchanged shards, and merges index/manifest"
)]
fn pack_dsv41_delta(
    src_dir: &Path,
    base_dir: &Path,
    dst_dir: &Path,
    opts: &Dsv41PackOptions,
) -> Result<Dsv41PackSummary> {
    let t0 = Instant::now();
    if let Some(ref m) = opts.only_matrix {
        ensure!(
            matches!(m.as_str(), "w1" | "w2" | "w3"),
            "invalid only_matrix `{m}`; expected one of: w1, w2, w3"
        );
    }

    let base_manifest = Dsv41QuantManifest::load(base_dir)
        .with_context(|| format!("loading base manifest from {}", base_dir.display()))?;
    let base_index_path = base_dir.join("model.safetensors.index.json");
    let base_index_text = fs::read_to_string(&base_index_path)
        .with_context(|| format!("reading {}", base_index_path.display()))?;
    let base_index_root: Value = serde_json::from_str(&base_index_text)
        .with_context(|| format!("parsing {}", base_index_path.display()))?;
    let mut merged_weight_map: BTreeMap<String, String> = base_index_root
        .get("weight_map")
        .and_then(Value::as_object)
        .ok_or_else(|| anyhow::anyhow!("missing weight_map in {}", base_index_path.display()))?
        .iter()
        .filter_map(|(k, v)| v.as_str().map(|s| (k.clone(), s.to_owned())))
        .collect();

    let src_index = StreamingSourceIndex::open(src_dir)?;
    let mut layer_experts: BTreeMap<usize, BTreeMap<(usize, String, String), String>> =
        BTreeMap::new();
    let mut max_layer: Option<usize> = None;
    for name in src_index.tensors.keys() {
        if let Some((l, sub)) = parse_layer_index(name) {
            max_layer = Some(max_layer.map_or(l, |m| m.max(l)));
            if let Some((e, proj, suf)) = parse_expert_subpath(sub) {
                layer_experts
                    .entry(l)
                    .or_default()
                    .insert((e, proj.to_owned(), suf.to_owned()), name.clone());
            }
        }
    }

    let num_hidden_layers = read_config_layer_count(src_dir, max_layer)?;
    ensure!(
        base_manifest.num_hidden_layers == num_hidden_layers,
        "base manifest num_hidden_layers ({}) != source ({num_hidden_layers})",
        base_manifest.num_hidden_layers
    );
    let effective_stage = opts.stage.or(base_manifest.stage);
    let (stage_start, stage_end) = match effective_stage {
        None => (0, num_hidden_layers),
        Some((s, e)) => {
            ensure!(
                s < e && e <= num_hidden_layers,
                "invalid stage range ({s}, {e}) for num_hidden_layers={num_hidden_layers}"
            );
            (s, e)
        }
    };

    fs::create_dir_all(dst_dir)
        .with_context(|| format!("creating delta output directory {}", dst_dir.display()))?;

    let target_gs = opts.recipe.group_shift();
    let mut manifest_layers = base_manifest.layers.clone();
    let mut delta_shard_names: BTreeSet<String> = BTreeSet::new();
    let mut total_delta_written_bytes = 0u64;

    // Identify changed (layer, proj) pairs before initializing CUDA packer.
    let mut work_items: Vec<(usize, &'static str, MoeMatrixFormat)> = Vec::new();
    for l in stage_start..stage_end {
        let (w1_t, w3_t, w2_t) = opts.recipe.layer_formats_for_layer(l, num_hidden_layers);
        let base_spec = manifest_layers.get(&l).cloned();
        for (proj, target_fmt) in [("w1", w1_t), ("w3", w3_t), ("w2", w2_t)] {
            if let Some(ref only) = opts.only_matrix
                && only != proj
            {
                continue;
            }
            let changed = match &base_spec {
                None => true,
                Some(spec) => {
                    let cur_fmt = match proj {
                        "w1" => spec.w1,
                        "w3" => spec.w3,
                        "w2" => spec.w2,
                        _ => unreachable!(),
                    };
                    cur_fmt != target_fmt
                        || (target_fmt != MoeMatrixFormat::Nvfp4 && spec.group_shift != target_gs)
                }
            };
            if changed {
                work_items.push((l, proj, target_fmt));
            }
        }
    }

    let needs_absvq = work_items
        .iter()
        .any(|&(_, _, fmt)| fmt.rotated_chunk_bytes().is_some());
    let mut cal_streamer = if opts.ldlq.enabled && needs_absvq {
        let cal_tokens = resolve_pack_ldlq_tokens(src_dir, opts)?;
        Some(Dsv41CalibStreamer::open(
            src_dir,
            &cal_tokens,
            64 * 1024 * 1024,
        )?)
    } else {
        None
    };
    let gpu_packer: Option<GpuAbsVqPacker> = if needs_absvq {
        #[cfg(any(target_os = "linux", target_os = "windows"))]
        {
            match GpuAbsVqPacker::new(0) {
                Ok(p) => {
                    eprintln!(
                        "[pack-delta] using CUDA GPU canonical AbsVQ quantizer (laminar_quant_nvfp4_to_absvq* + laminar_ldlq_*)"
                    );
                    Some(p)
                }
                Err(err) => {
                    eprintln!(
                        "[pack-delta] CUDA GPU AbsVQ quantizer unavailable ({err:#}); falling back to CPU"
                    );
                    None
                }
            }
        }
        #[cfg(not(any(target_os = "linux", target_os = "windows")))]
        {
            None
        }
    } else {
        None
    };

    let mut cached_ldlq: Option<(usize, LayerLdlqFactors)> = None;
    let mut tmp_writer = StreamingShardWriter::new(dst_dir)?;
    for (idx, &(l, proj, target_fmt)) in work_items.iter().enumerate() {
        let item_t0 = Instant::now();
        let exp_map = layer_experts
            .get(&l)
            .ok_or_else(|| anyhow::anyhow!("delta pack: missing routed experts for layer {l}"))?;
        let n_experts = exp_map
            .keys()
            .map(|(e, _, _)| *e)
            .max()
            .map_or(0, |m| m + 1);
        ensure!(n_experts > 0, "layer {l}: no routed experts found");

        if let Some(ref mut streamer) = cal_streamer
            && cached_ldlq.as_ref().is_none_or(|(cl, _)| *cl != l)
        {
            let lf = streamer.collect_layer_factors(l, &opts.ldlq)?;
            cached_ldlq = Some((l, lf));
        }

        let mut pool = ShardReaderPool::new();
        pack_layer_expert_proj(
            l,
            proj,
            n_experts,
            target_fmt,
            target_gs,
            exp_map,
            &src_index,
            &mut pool,
            &mut tmp_writer,
            gpu_packer.as_ref(),
            cached_ldlq.as_ref().map(|(_, lf)| lf),
            &opts.ldlq,
        )?;

        // Prefix `siphon-delta-...` sorts lexicographically AFTER `model-...` so
        // `SafetensorsShardIndex::open` always resolves upgraded keys to the delta shard.
        let delta_fname = format!("siphon-delta-{proj}-layer-{l:02}.safetensors");
        let delta_path = dst_dir.join(&delta_fname);
        let (written_names, shard_bytes) =
            write_pending_to_shard_path(&delta_path, &tmp_writer.pending)?;
        tmp_writer.pending.clear();
        tmp_writer.pending_bytes = 0;

        // Remove superseded tensor keys for this (layer, proj) before inserting new keys.
        for suf in ["weight", "scale", "weight_scale", "weight_scale_2"] {
            merged_weight_map.remove(&format!("layers.{l}.ffn.experts.{proj}.{suf}"));
        }
        for name in written_names {
            merged_weight_map.insert(name, delta_fname.clone());
        }
        delta_shard_names.insert(delta_fname);
        total_delta_written_bytes += shard_bytes;

        let entry = manifest_layers.entry(l).or_insert(Dsv41LayerQuantSpec {
            w1: target_fmt,
            w3: target_fmt,
            w2: target_fmt,
            group_shift: target_gs,
        });
        match proj {
            "w1" => entry.w1 = target_fmt,
            "w3" => entry.w3 = target_fmt,
            "w2" => entry.w2 = target_fmt,
            _ => unreachable!(),
        }
        if target_fmt != MoeMatrixFormat::Nvfp4 {
            entry.group_shift = target_gs;
        }

        eprintln!(
            "[pack-delta] {}/{} L{l}.{proj} -> {target_fmt:?} ({:.2} GiB in {:.1}s)",
            idx + 1,
            work_items.len(),
            shard_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            item_t0.elapsed().as_secs_f64()
        );
    }

    // Hardlink (or re-symlink) unchanged base shards still referenced by `merged_weight_map`.
    let same_dir = fs::canonicalize(base_dir).ok() == fs::canonicalize(dst_dir).ok();
    let mut reused_shards: BTreeSet<String> = BTreeSet::new();
    for fname in merged_weight_map.values() {
        if delta_shard_names.contains(fname) {
            continue;
        }
        reused_shards.insert(fname.clone());
    }
    if !same_dir {
        for fname in &reused_shards {
            let p = Path::new(fname);
            if p.is_absolute() {
                continue;
            }
            let src_shard = base_dir.join(fname);
            let dst_shard = dst_dir.join(fname);
            if src_shard.exists() || src_shard.symlink_metadata().is_ok() {
                hardlink_or_symlink_shard(&src_shard, &dst_shard)?;
            }
        }
    }

    // Compute total_size across all referenced shards in dst_dir.
    let mut total_index_size = 0u64;
    let unique_shards: BTreeSet<&String> = merged_weight_map.values().collect();
    for fname in unique_shards {
        let p = Path::new(fname);
        let full = if p.is_absolute() {
            p.to_path_buf()
        } else {
            dst_dir.join(fname)
        };
        if let Ok(meta) = fs::metadata(&full) {
            total_index_size += meta.len();
        }
    }

    let index = IndexFile {
        metadata: IndexMetadata {
            total_size: total_index_size,
        },
        weight_map: merged_weight_map,
    };
    let num_tensors = index.weight_map.len();
    fs::write(
        dst_dir.join("model.safetensors.index.json"),
        serde_json::to_string_pretty(&index)?,
    )?;

    let has_t16 = manifest_layers
        .values()
        .chain(base_manifest.mtp_layers.values())
        .any(|s| s.w1.is_t16() || s.w3.is_t16() || s.w2.is_t16());
    let output_gain_correction = if opts.ldlq.output_gain == OutputGainMode::Off {
        base_manifest.output_gain_correction.clone()
    } else {
        Some(opts.ldlq.output_gain.as_str().to_owned())
    };
    let manifest = Dsv41QuantManifest {
        format: DSV41_MANIFEST_FORMAT.to_owned(),
        recipe: opts.recipe,
        moe_group_shift: target_gs,
        contiguous_moe_slabs: true,
        num_hidden_layers,
        stage: effective_stage,
        layers: manifest_layers,
        mtp_layers: base_manifest.mtp_layers.clone(),
        engram_shards: base_manifest.engram_shards.clone(),
        t16_state_bits: has_t16.then_some(10),
        t16_mul: has_t16.then(|| "0x9597".to_owned()),
        output_gain_correction,
    };
    fs::write(
        dst_dir.join(DSV41_MANIFEST_FILENAME),
        serde_json::to_string_pretty(&manifest)?,
    )?;
    if !same_dir {
        copy_metadata_assets(base_dir, dst_dir)?;
    }

    Ok(Dsv41PackSummary {
        recipe: opts.recipe,
        stage: effective_stage,
        num_shards: delta_shard_names.len(),
        num_reused_shards: reused_shards.len(),
        num_engram_shards: manifest.engram_shards.len(),
        num_tensors,
        total_written_bytes: total_delta_written_bytes,
        elapsed_secs: t0.elapsed().as_secs_f64(),
    })
}

/// Fast MTP-only repack for an already-packed DeepSeek-V4.1 checkpoint: hardlinks/reuses all
/// unchanged backbone/embed/head/engram shards from `src_dir` and rewrites ONLY `mtp.*` into
/// dedicated `siphon-mtp-{m:02}.safetensors` shards with `T16` (`K=2..=8`, `g256`,
/// `data-free-var`) routed experts.
#[expect(
    clippy::too_many_lines,
    reason = "repacks only mtp.* shards from an existing checkpoint, omits obsolete raw MTP shards, hardlinks unchanged shards, and updates index + manifest"
)]
fn pack_dsv41_repack_mtp_only(
    src_dir: &Path,
    dst_dir: &Path,
    opts: &Dsv41PackOptions,
) -> Result<Dsv41PackSummary> {
    let t0 = Instant::now();
    let mtp_k = opts
        .mtp_t16_k
        .ok_or_else(|| anyhow::anyhow!("--repack-mtp-only requires --mtp-t16 <K> (K in 2..=8)"))?;
    let mtp_fmt = t16_format_from_k(mtp_k)?;

    let base_manifest = Dsv41QuantManifest::load_optional(src_dir)?;
    let src_index = StreamingSourceIndex::open(src_dir)?;

    let mut merged_weight_map: BTreeMap<String, String> = {
        let index_path = src_dir.join("model.safetensors.index.json");
        if index_path.is_file() {
            let text = fs::read_to_string(&index_path)
                .with_context(|| format!("reading {}", index_path.display()))?;
            let root: Value = serde_json::from_str(&text)
                .with_context(|| format!("parsing {}", index_path.display()))?;
            root.get("weight_map")
                .and_then(Value::as_object)
                .ok_or_else(|| anyhow::anyhow!("missing weight_map in {}", index_path.display()))?
                .iter()
                .filter_map(|(k, v)| v.as_str().map(|s| (k.clone(), s.to_owned())))
                .collect()
        } else {
            src_index
                .tensors
                .iter()
                .map(|(k, loc)| {
                    let fname = loc
                        .shard_path
                        .file_name()
                        .and_then(|s| s.to_str())
                        .map_or_else(
                            || loc.shard_path.to_string_lossy().into_owned(),
                            ToOwned::to_owned,
                        );
                    (k.clone(), fname)
                })
                .collect()
        }
    };

    let mut mtp_keys: Vec<String> = Vec::new();
    let mut max_layer: Option<usize> = None;
    for name in src_index.tensors.keys() {
        if name.starts_with("mtp.") {
            mtp_keys.push(name.clone());
        } else if let Some((l, _)) = parse_layer_index(name) {
            max_layer = Some(max_layer.map_or(l, |m| m.max(l)));
        }
    }
    let PartitionedMtpKeys {
        non_expert: mtp_non_expert,
        experts: mtp_experts,
        other: mtp_other,
    } = partition_mtp_keys(&mtp_keys);
    ensure!(
        !mtp_experts.is_empty(),
        "repack_mtp_only: no raw per-expert mtp.{{m}}.ffn.experts.{{e}}.* tensors found in {}",
        src_dir.display()
    );

    let num_hidden_layers = match &base_manifest {
        Some(m) => m.num_hidden_layers,
        None => read_config_layer_count(src_dir, max_layer)?,
    };

    fs::create_dir_all(dst_dir)
        .with_context(|| format!("creating MTP repack output directory {}", dst_dir.display()))?;

    let gpu_packer: Option<GpuAbsVqPacker> = {
        #[cfg(any(target_os = "linux", target_os = "windows"))]
        {
            match GpuAbsVqPacker::new(0) {
                Ok(p) => {
                    eprintln!(
                        "[pack-mtp] using CUDA GPU canonical T16 quantizer for mtp.* experts"
                    );
                    Some(p)
                }
                Err(err) => {
                    eprintln!(
                        "[pack-mtp] CUDA GPU quantizer unavailable ({err:#}); falling back to CPU"
                    );
                    None
                }
            }
        }
        #[cfg(not(any(target_os = "linux", target_os = "windows")))]
        {
            None
        }
    };

    // Remove all old `mtp.*` entries so obsolete raw-MTP-only shards are not carried over.
    merged_weight_map.retain(|k, _| !k.starts_with("mtp."));

    let mtp_ldlq_cfg = resolve_mtp_t16_ldlq_cfg(&opts.ldlq);
    let mut tmp_writer = StreamingShardWriter::new(dst_dir)?;
    let mut new_mtp_shards: BTreeSet<String> = BTreeSet::new();
    let mut manifest_mtp_layers = BTreeMap::new();
    let mut total_mtp_written_bytes = 0u64;

    let mtp_indices: BTreeSet<usize> = mtp_non_expert
        .keys()
        .chain(mtp_experts.keys())
        .copied()
        .collect();
    for m in mtp_indices {
        let m_t0 = Instant::now();
        let packed = pack_mtp_layer_into_writer(
            m,
            mtp_fmt,
            mtp_non_expert.get(&m).map_or(&[], Vec::as_slice),
            mtp_experts.get(&m),
            &src_index,
            &mut tmp_writer,
            gpu_packer.as_ref(),
            &mtp_ldlq_cfg,
        )?;
        let shard_fname = format!("siphon-mtp-{m:02}.safetensors");
        let shard_path = dst_dir.join(&shard_fname);
        let (written_names, shard_bytes) =
            write_pending_to_shard_path(&shard_path, &tmp_writer.pending)?;
        tmp_writer.pending.clear();
        tmp_writer.pending_bytes = 0;

        for name in written_names {
            merged_weight_map.insert(name, shard_fname.clone());
        }
        new_mtp_shards.insert(shard_fname);
        total_mtp_written_bytes += shard_bytes;
        if packed {
            manifest_mtp_layers.insert(
                m,
                Dsv41LayerQuantSpec {
                    w1: mtp_fmt,
                    w3: mtp_fmt,
                    w2: mtp_fmt,
                    group_shift: 8,
                },
            );
        }
        eprintln!(
            "[pack-mtp] mtp.{m} -> {mtp_fmt:?} ({:.2} GiB in {:.1}s)",
            shard_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            m_t0.elapsed().as_secs_f64()
        );
    }

    if !mtp_other.is_empty() {
        let mut pool = ShardReaderPool::new();
        for name in &mtp_other {
            let loc = &src_index.tensors[name];
            let data = pool.read_tensor_bytes(loc)?;
            tmp_writer.push(name.clone(), loc.dtype.clone(), loc.shape.clone(), data);
        }
        let shard_fname = "siphon-mtp-misc.safetensors".to_owned();
        let (written_names, shard_bytes) =
            write_pending_to_shard_path(&dst_dir.join(&shard_fname), &tmp_writer.pending)?;
        tmp_writer.pending.clear();
        tmp_writer.pending_bytes = 0;
        for name in written_names {
            merged_weight_map.insert(name, shard_fname.clone());
        }
        new_mtp_shards.insert(shard_fname);
        total_mtp_written_bytes += shard_bytes;
    }

    // Hardlink (or re-symlink) ONLY the unchanged non-MTP shards still referenced by weight_map.
    let same_dir = fs::canonicalize(src_dir).ok() == fs::canonicalize(dst_dir).ok();
    let mut reused_shards: BTreeSet<String> = BTreeSet::new();
    for fname in merged_weight_map.values() {
        if new_mtp_shards.contains(fname) {
            continue;
        }
        reused_shards.insert(fname.clone());
    }
    if !same_dir {
        for fname in &reused_shards {
            let p = Path::new(fname);
            if p.is_absolute() {
                continue;
            }
            let src_shard = src_dir.join(fname);
            let dst_shard = dst_dir.join(fname);
            if src_shard.exists() || src_shard.symlink_metadata().is_ok() {
                hardlink_or_symlink_shard(&src_shard, &dst_shard)?;
            }
        }
    }

    let mut total_index_size = 0u64;
    let unique_shards: BTreeSet<&String> = merged_weight_map.values().collect();
    for fname in unique_shards {
        let p = Path::new(fname);
        let full = if p.is_absolute() {
            p.to_path_buf()
        } else {
            dst_dir.join(fname)
        };
        if let Ok(meta) = fs::metadata(&full) {
            total_index_size += meta.len();
        }
    }

    let index = IndexFile {
        metadata: IndexMetadata {
            total_size: total_index_size,
        },
        weight_map: merged_weight_map,
    };
    let num_tensors = index.weight_map.len();
    fs::write(
        dst_dir.join("model.safetensors.index.json"),
        serde_json::to_string_pretty(&index)?,
    )?;

    let (recipe, moe_group_shift, contiguous_moe_slabs, stage, layers, engram_shards, gain_str) =
        match base_manifest {
            Some(bm) => (
                bm.recipe,
                bm.moe_group_shift,
                bm.contiguous_moe_slabs,
                bm.stage,
                bm.layers,
                bm.engram_shards,
                bm.output_gain_correction
                    .or_else(|| Some(mtp_ldlq_cfg.output_gain.as_str().to_owned())),
            ),
            None => (
                opts.recipe,
                8,
                true,
                opts.stage,
                BTreeMap::new(),
                BTreeMap::new(),
                Some(mtp_ldlq_cfg.output_gain.as_str().to_owned()),
            ),
        };
    let manifest = Dsv41QuantManifest {
        format: DSV41_MANIFEST_FORMAT.to_owned(),
        recipe,
        moe_group_shift,
        contiguous_moe_slabs,
        num_hidden_layers,
        stage,
        layers,
        mtp_layers: manifest_mtp_layers,
        engram_shards,
        t16_state_bits: Some(10),
        t16_mul: Some("0x9597".to_owned()),
        output_gain_correction: gain_str,
    };
    fs::write(
        dst_dir.join(DSV41_MANIFEST_FILENAME),
        serde_json::to_string_pretty(&manifest)?,
    )?;
    if !same_dir {
        copy_metadata_assets(src_dir, dst_dir)?;
    }

    Ok(Dsv41PackSummary {
        recipe,
        stage,
        num_shards: new_mtp_shards.len(),
        num_reused_shards: reused_shards.len(),
        num_engram_shards: manifest.engram_shards.len(),
        num_tensors,
        total_written_bytes: total_mtp_written_bytes,
        elapsed_secs: t0.elapsed().as_secs_f64(),
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "copies non-expert mtp.{m}.* verbatim and quantizes mtp.{m}.ffn.experts.* to T16 slabs into StreamingShardWriter"
)]
fn pack_mtp_layer_into_writer(
    mtp_idx: usize,
    mtp_fmt: MoeMatrixFormat,
    non_expert_keys: &[String],
    experts_map: Option<&ExpertKeyMap>,
    src_index: &StreamingSourceIndex,
    writer: &mut StreamingShardWriter,
    gpu_packer: Option<&GpuAbsVqPacker>,
    mtp_ldlq_cfg: &Dsv41LdlqConfig,
) -> Result<bool> {
    let mut pool = ShardReaderPool::new();
    for name in non_expert_keys {
        let loc = &src_index.tensors[name];
        let data = pool.read_tensor_bytes(loc)?;
        writer.push(name.clone(), loc.dtype.clone(), loc.shape.clone(), data);
    }
    let Some(exp_map) = experts_map else {
        return Ok(false);
    };
    let n_experts = exp_map
        .keys()
        .map(|(e, _, _)| *e)
        .max()
        .map_or(0, |m| m + 1);
    ensure!(n_experts > 0, "mtp.{mtp_idx}: no routed experts found");
    let ffn_prefix = format!("mtp.{mtp_idx}.ffn");
    for proj in ["w1", "w3", "w2"] {
        let ew = pack_layer_expert_proj_to_weight(
            mtp_idx,
            proj,
            n_experts,
            mtp_fmt,
            8,
            exp_map,
            src_index,
            &mut pool,
            gpu_packer,
            None,
            mtp_ldlq_cfg,
        )?;
        push_expert_weight_to_writer(&ffn_prefix, proj, ew, writer)?;
    }
    Ok(true)
}

#[expect(
    clippy::too_many_arguments,
    reason = "wrapper pushing packed expert slab directly to StreamingShardWriter"
)]
fn pack_layer_expert_proj(
    layer_id: usize,
    proj: &str,
    n_experts: usize,
    target_fmt: MoeMatrixFormat,
    group_shift: u32,
    exp_map: &BTreeMap<(usize, String, String), String>,
    src_index: &StreamingSourceIndex,
    pool: &mut ShardReaderPool,
    writer: &mut StreamingShardWriter,
    gpu_packer: Option<&GpuAbsVqPacker>,
    ldlq_factors: Option<&LayerLdlqFactors>,
    ldlq_cfg: &Dsv41LdlqConfig,
) -> Result<()> {
    let ew = pack_layer_expert_proj_to_weight(
        layer_id,
        proj,
        n_experts,
        target_fmt,
        group_shift,
        exp_map,
        src_index,
        pool,
        gpu_packer,
        ldlq_factors,
        ldlq_cfg,
    )?;
    push_expert_weight_to_writer(&format!("layers.{layer_id}.ffn"), proj, ew, writer)
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "packs one (layer, proj) NVFP4 routed-expert slab into Dsv41ExpertWeight with optional Hybrid LDLQ and post-processing"
)]
fn pack_layer_expert_proj_to_weight(
    layer_id: usize,
    proj: &str,
    n_experts: usize,
    target_fmt: MoeMatrixFormat,
    group_shift: u32,
    exp_map: &BTreeMap<(usize, String, String), String>,
    src_index: &StreamingSourceIndex,
    pool: &mut ShardReaderPool,
    gpu_packer: Option<&GpuAbsVqPacker>,
    ldlq_factors: Option<&LayerLdlqFactors>,
    ldlq_cfg: &Dsv41LdlqConfig,
) -> Result<crate::dsv41::Dsv41ExpertWeight> {
    use crate::dsv41::Dsv41ExpertWeight as Ew;
    let first_weight_key = exp_map
        .get(&(0, proj.to_owned(), "weight".to_owned()))
        .ok_or_else(|| anyhow::anyhow!("layer {layer_id}: missing expert 0 `{proj}.weight`"))?;
    let first_weight_loc = &src_index.tensors[first_weight_key];
    ensure!(
        first_weight_loc.shape.len() == 2,
        "layer {layer_id}: `{first_weight_key}` must be 2D (got {:?})",
        first_weight_loc.shape
    );
    let out_dim = first_weight_loc.shape[0];
    let packed_k = first_weight_loc.shape[1];
    let in_dim = packed_k * 2;
    let s_cols = in_dim / 16;

    let mut nvfp4_q = vec![0u8; n_experts * out_dim * packed_k];
    let mut nvfp4_s = vec![0u8; n_experts * out_dim * s_cols];
    let mut gs2 = vec![1.0f32; n_experts];

    let is_nvfp4_src = exp_map.contains_key(&(0, proj.to_owned(), "weight_scale".to_owned()));
    let q_stride = out_dim * packed_k;
    let s_stride = out_dim * s_cols;
    if is_nvfp4_src {
        for e in 0..n_experts {
            let wk = exp_map
                .get(&(e, proj.to_owned(), "weight".to_owned()))
                .ok_or_else(|| {
                    anyhow::anyhow!("layer {layer_id}: missing expert {e} `{proj}.weight`")
                })?;
            let sk = exp_map
                .get(&(e, proj.to_owned(), "weight_scale".to_owned()))
                .ok_or_else(|| {
                    anyhow::anyhow!("layer {layer_id}: missing expert {e} `{proj}.weight_scale`")
                })?;
            let g2k = exp_map
                .get(&(e, proj.to_owned(), "weight_scale_2".to_owned()))
                .ok_or_else(|| {
                    anyhow::anyhow!("layer {layer_id}: missing expert {e} `{proj}.weight_scale_2`")
                })?;

            let w_loc = &src_index.tensors[wk];
            let s_loc = &src_index.tensors[sk];
            let g2_loc = &src_index.tensors[g2k];
            ensure!(
                w_loc.shape == [out_dim, packed_k],
                "layer {layer_id} expert {e} `{proj}.weight` shape {:?} != [{out_dim}, {packed_k}]",
                w_loc.shape
            );
            ensure!(
                s_loc.shape == [out_dim, s_cols],
                "layer {layer_id} expert {e} `{proj}.weight_scale` shape {:?} != [{out_dim}, {s_cols}]",
                s_loc.shape
            );
            ensure!(
                g2_loc.byte_len == 4,
                "layer {layer_id} expert {e} `{proj}.weight_scale_2` must be 4-byte F32"
            );

            pool.read_tensor_into(w_loc, &mut nvfp4_q[e * q_stride..(e + 1) * q_stride])?;
            pool.read_tensor_into(s_loc, &mut nvfp4_s[e * s_stride..(e + 1) * s_stride])?;
            let mut g2_buf = [0u8; 4];
            pool.read_tensor_into(g2_loc, &mut g2_buf)?;
            gs2[e] = f32::from_le_bytes(g2_buf);
        }
    } else {
        // Source is per-expert MXFP4 (`weight` + `scale` block-32 UE8M0, e.g. built-in DSpark
        // `mtp.0..2` experts). Losslessly repack each expert into NVFP4 (`repack_mxfp4_to_nvfp4`,
        // 132.8 dB SQNR) so BOTH GPU and CPU T16/AbsVQ quantizers run identically.
        ensure!(
            in_dim.is_multiple_of(32),
            "layer {layer_id} `{proj}` MXFP4 in_dim ({in_dim}) must be a multiple of 32"
        );
        let mx_s_cols = in_dim / 32;
        let mut exp_q = vec![0u8; q_stride];
        let mut exp_s = vec![0u8; out_dim * mx_s_cols];
        for e in 0..n_experts {
            let wk = exp_map
                .get(&(e, proj.to_owned(), "weight".to_owned()))
                .ok_or_else(|| {
                    anyhow::anyhow!("layer {layer_id}: missing expert {e} `{proj}.weight`")
                })?;
            let sk = exp_map
                .get(&(e, proj.to_owned(), "scale".to_owned()))
                .ok_or_else(|| {
                    anyhow::anyhow!("layer {layer_id}: missing expert {e} `{proj}.scale`")
                })?;
            let w_loc = &src_index.tensors[wk];
            let s_loc = &src_index.tensors[sk];
            ensure!(
                w_loc.shape == [out_dim, packed_k],
                "layer {layer_id} expert {e} `{proj}.weight` shape {:?} != [{out_dim}, {packed_k}]",
                w_loc.shape
            );
            ensure!(
                s_loc.shape == [out_dim, mx_s_cols],
                "layer {layer_id} expert {e} `{proj}.scale` shape {:?} != [{out_dim}, {mx_s_cols}]",
                s_loc.shape
            );
            pool.read_tensor_into(w_loc, &mut exp_q)?;
            pool.read_tensor_into(s_loc, &mut exp_s)?;
            let (q_e, s_e, g_e) =
                crate::absvq::repack_mxfp4_to_nvfp4(&exp_q, &exp_s, out_dim, in_dim);
            nvfp4_q[e * q_stride..(e + 1) * q_stride].copy_from_slice(&q_e);
            nvfp4_s[e * s_stride..(e + 1) * s_stride].copy_from_slice(&s_e);
            gs2[e] = g_e;
        }
    }

    let n_rows = n_experts * out_dim;
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    let _ = gpu_packer;
    match target_fmt {
        MoeMatrixFormat::AbsVq4d256
        | MoeMatrixFormat::AbsVq4096
        | MoeMatrixFormat::AbsVq8d256
        | MoeMatrixFormat::AbsVq8d16
        | MoeMatrixFormat::QtipV2K3
        | MoeMatrixFormat::QtipV2K4
        | MoeMatrixFormat::QtipV2K5
        | MoeMatrixFormat::QtipV2K6
        | MoeMatrixFormat::QtipV2K7
        | MoeMatrixFormat::T16K2
        | MoeMatrixFormat::T16K3
        | MoeMatrixFormat::T16K4
        | MoeMatrixFormat::T16K5
        | MoeMatrixFormat::T16K6
        | MoeMatrixFormat::T16K7
        | MoeMatrixFormat::T16K8 => {
            ensure!(
                in_dim.is_multiple_of(256),
                "layer {layer_id} `{proj}` in_dim ({in_dim}) must be a multiple of 256 for {target_fmt:?}"
            );
            let ldlq_proj = match proj {
                "w2" => LdlqExpertProj::W2,
                "w3" => LdlqExpertProj::W3,
                _ => LdlqExpertProj::W1,
            };
            let want_refit = ldlq_factors.is_some()
                && ldlq_cfg.joint_scale_refit
                && matches!(ldlq_proj, LdlqExpertProj::W1 | LdlqExpertProj::W3);
            let gpu_gain = if want_refit {
                OutputGainMode::Off
            } else {
                ldlq_cfg.output_gain
            };
            #[cfg(not(any(target_os = "linux", target_os = "windows")))]
            let _ = gpu_gain;
            let (q_bytes, mut s_bytes, gain_applied_on_gpu) = if let Some(lf) = ldlq_factors {
                #[cfg(any(target_os = "linux", target_os = "windows"))]
                if let Some(gpu) = gpu_packer {
                    gpu.quantize_slab_hybrid_ldlq_with_gain(
                        target_fmt,
                        ldlq_proj,
                        &nvfp4_q,
                        &nvfp4_s,
                        &gs2,
                        n_experts,
                        out_dim,
                        in_dim,
                        group_shift,
                        lf,
                        None,
                        gpu_gain,
                    )?
                } else if ldlq_proj == LdlqExpertProj::W2 {
                    let (c, s) = quantize_nvfp4_slab_block256_ldlq(
                        target_fmt,
                        &nvfp4_q,
                        &nvfp4_s,
                        &gs2,
                        n_experts,
                        out_dim,
                        in_dim,
                        group_shift,
                        lf,
                        None,
                    )?;
                    (c, s, false)
                } else {
                    let (c, s) = quantize_nvfp4_slab_full_ldlq(
                        target_fmt,
                        &nvfp4_q,
                        &nvfp4_s,
                        &gs2,
                        n_experts,
                        out_dim,
                        in_dim,
                        group_shift,
                        &lf.w13,
                        None,
                    )?;
                    (c, s, false)
                }
                #[cfg(not(any(target_os = "linux", target_os = "windows")))]
                if ldlq_proj == LdlqExpertProj::W2 {
                    let (c, s) = quantize_nvfp4_slab_block256_ldlq(
                        target_fmt,
                        &nvfp4_q,
                        &nvfp4_s,
                        &gs2,
                        n_experts,
                        out_dim,
                        in_dim,
                        group_shift,
                        lf,
                        None,
                    )?;
                    (c, s, false)
                } else {
                    let (c, s) = quantize_nvfp4_slab_full_ldlq(
                        target_fmt,
                        &nvfp4_q,
                        &nvfp4_s,
                        &gs2,
                        n_experts,
                        out_dim,
                        in_dim,
                        group_shift,
                        &lf.w13,
                        None,
                    )?;
                    (c, s, false)
                }
            } else {
                #[cfg(any(target_os = "linux", target_os = "windows"))]
                if let Some(gpu) = gpu_packer {
                    if !target_fmt.is_qtip_v2() && !target_fmt.is_t16() {
                        let (c, s) = gpu.quantize_slab(
                            target_fmt,
                            &nvfp4_q,
                            &nvfp4_s,
                            &gs2,
                            n_experts,
                            out_dim,
                            in_dim,
                            group_shift,
                        )?;
                        (c, s, false)
                    } else if group_shift == 8 {
                        gpu.quantize_slab_unweighted_with_gain(
                            target_fmt,
                            &nvfp4_q,
                            &nvfp4_s,
                            &gs2,
                            n_experts,
                            out_dim,
                            in_dim,
                            group_shift,
                            gpu_gain,
                        )?
                    } else if let Some(k_bits) = target_fmt.qtip_v2_k_bits() {
                        let (c, s) = crate::qtip::quantize_nvfp4_slab_to_qtip_v2(
                            k_bits,
                            &nvfp4_q,
                            &nvfp4_s,
                            &gs2,
                            n_rows,
                            in_dim,
                            group_shift,
                        );
                        (c, s, false)
                    } else {
                        let k_bits = target_fmt.t16_k_bits().expect("t16 k_bits");
                        let (c, s) = crate::t16::quantize_nvfp4_slab_to_t16(
                            k_bits,
                            &nvfp4_q,
                            &nvfp4_s,
                            &gs2,
                            n_rows,
                            in_dim,
                            group_shift,
                        );
                        (c, s, false)
                    }
                } else {
                    let (c, s) = match target_fmt {
                        MoeMatrixFormat::AbsVq4d256 => quantize_nvfp4_slab_to_absvq4d256(
                            &nvfp4_q,
                            &nvfp4_s,
                            &gs2,
                            n_rows,
                            in_dim,
                            group_shift,
                        ),
                        MoeMatrixFormat::AbsVq4096 => quantize_nvfp4_slab_to_absvq4096(
                            &nvfp4_q,
                            &nvfp4_s,
                            &gs2,
                            n_rows,
                            in_dim,
                            group_shift,
                        ),
                        MoeMatrixFormat::AbsVq8d256 => quantize_nvfp4_slab_to_absvq8d256(
                            &nvfp4_q,
                            &nvfp4_s,
                            &gs2,
                            n_rows,
                            in_dim,
                            group_shift,
                        ),
                        MoeMatrixFormat::AbsVq8d16 => quantize_nvfp4_slab_to_absvq8d16(
                            &nvfp4_q,
                            &nvfp4_s,
                            &gs2,
                            n_rows,
                            in_dim,
                            group_shift,
                        ),
                        MoeMatrixFormat::QtipV2K3
                        | MoeMatrixFormat::QtipV2K4
                        | MoeMatrixFormat::QtipV2K5
                        | MoeMatrixFormat::QtipV2K6
                        | MoeMatrixFormat::QtipV2K7 => {
                            let k_bits = target_fmt.qtip_v2_k_bits().expect("qtip k_bits");
                            crate::qtip::quantize_nvfp4_slab_to_qtip_v2(
                                k_bits,
                                &nvfp4_q,
                                &nvfp4_s,
                                &gs2,
                                n_rows,
                                in_dim,
                                group_shift,
                            )
                        }
                        MoeMatrixFormat::T16K2
                        | MoeMatrixFormat::T16K3
                        | MoeMatrixFormat::T16K4
                        | MoeMatrixFormat::T16K5
                        | MoeMatrixFormat::T16K6
                        | MoeMatrixFormat::T16K7
                        | MoeMatrixFormat::T16K8 => {
                            let k_bits = target_fmt.t16_k_bits().expect("t16 k_bits");
                            crate::t16::quantize_nvfp4_slab_to_t16(
                                k_bits,
                                &nvfp4_q,
                                &nvfp4_s,
                                &gs2,
                                n_rows,
                                in_dim,
                                group_shift,
                            )
                        }
                        _ => unreachable!(),
                    };
                    (c, s, false)
                }
                #[cfg(not(any(target_os = "linux", target_os = "windows")))]
                {
                    let (c, s) = match target_fmt {
                        MoeMatrixFormat::AbsVq4d256 => quantize_nvfp4_slab_to_absvq4d256(
                            &nvfp4_q,
                            &nvfp4_s,
                            &gs2,
                            n_rows,
                            in_dim,
                            group_shift,
                        ),
                        MoeMatrixFormat::AbsVq4096 => quantize_nvfp4_slab_to_absvq4096(
                            &nvfp4_q,
                            &nvfp4_s,
                            &gs2,
                            n_rows,
                            in_dim,
                            group_shift,
                        ),
                        MoeMatrixFormat::AbsVq8d256 => quantize_nvfp4_slab_to_absvq8d256(
                            &nvfp4_q,
                            &nvfp4_s,
                            &gs2,
                            n_rows,
                            in_dim,
                            group_shift,
                        ),
                        MoeMatrixFormat::AbsVq8d16 => quantize_nvfp4_slab_to_absvq8d16(
                            &nvfp4_q,
                            &nvfp4_s,
                            &gs2,
                            n_rows,
                            in_dim,
                            group_shift,
                        ),
                        MoeMatrixFormat::QtipV2K3
                        | MoeMatrixFormat::QtipV2K4
                        | MoeMatrixFormat::QtipV2K5
                        | MoeMatrixFormat::QtipV2K6
                        | MoeMatrixFormat::QtipV2K7 => {
                            let k_bits = target_fmt.qtip_v2_k_bits().expect("qtip k_bits");
                            crate::qtip::quantize_nvfp4_slab_to_qtip_v2(
                                k_bits,
                                &nvfp4_q,
                                &nvfp4_s,
                                &gs2,
                                n_rows,
                                in_dim,
                                group_shift,
                            )
                        }
                        MoeMatrixFormat::T16K2
                        | MoeMatrixFormat::T16K3
                        | MoeMatrixFormat::T16K4
                        | MoeMatrixFormat::T16K5
                        | MoeMatrixFormat::T16K6
                        | MoeMatrixFormat::T16K7
                        | MoeMatrixFormat::T16K8 => {
                            let k_bits = target_fmt.t16_k_bits().expect("t16 k_bits");
                            crate::t16::quantize_nvfp4_slab_to_t16(
                                k_bits,
                                &nvfp4_q,
                                &nvfp4_s,
                                &gs2,
                                n_rows,
                                in_dim,
                                group_shift,
                            )
                        }
                        _ => unreachable!(),
                    };
                    (c, s, false)
                }
            };
            if want_refit || (ldlq_cfg.output_gain != OutputGainMode::Off && !gain_applied_on_gpu) {
                crate::dsv41_ldlq_post::postprocess_nvfp4_quantized_slab(
                    target_fmt,
                    &nvfp4_q,
                    &nvfp4_s,
                    &gs2,
                    n_experts,
                    out_dim,
                    in_dim,
                    group_shift,
                    &q_bytes,
                    &mut s_bytes,
                    None,
                    ldlq_factors.map(|lf| (ldlq_proj, lf)),
                    ldlq_cfg,
                )?;
            }
            let scales: Vec<u16> = s_bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| u16::from_le_bytes(*c))
                .collect();
            let ew = match target_fmt {
                MoeMatrixFormat::AbsVq4d256 => Ew::AbsVq4d256 {
                    codes: q_bytes,
                    scales,
                    num_experts: n_experts,
                    out_dim,
                    in_dim,
                    group_shift,
                },
                MoeMatrixFormat::AbsVq4096 => Ew::AbsVq4096 {
                    codes: q_bytes,
                    scales,
                    num_experts: n_experts,
                    out_dim,
                    in_dim,
                    group_shift,
                },
                MoeMatrixFormat::AbsVq8d256 => Ew::AbsVq8d256 {
                    codes: q_bytes,
                    scales,
                    num_experts: n_experts,
                    out_dim,
                    in_dim,
                    group_shift,
                },
                MoeMatrixFormat::AbsVq8d16 => Ew::AbsVq8d16 {
                    codes: q_bytes,
                    scales,
                    num_experts: n_experts,
                    out_dim,
                    in_dim,
                    group_shift,
                },
                MoeMatrixFormat::QtipV2K3 => Ew::QtipV2K3 {
                    codes: q_bytes,
                    scales,
                    num_experts: n_experts,
                    out_dim,
                    in_dim,
                    group_shift,
                },
                MoeMatrixFormat::QtipV2K4 => Ew::QtipV2K4 {
                    codes: q_bytes,
                    scales,
                    num_experts: n_experts,
                    out_dim,
                    in_dim,
                    group_shift,
                },
                MoeMatrixFormat::QtipV2K5 => Ew::QtipV2K5 {
                    codes: q_bytes,
                    scales,
                    num_experts: n_experts,
                    out_dim,
                    in_dim,
                    group_shift,
                },
                MoeMatrixFormat::QtipV2K6 => Ew::QtipV2K6 {
                    codes: q_bytes,
                    scales,
                    num_experts: n_experts,
                    out_dim,
                    in_dim,
                    group_shift,
                },
                MoeMatrixFormat::QtipV2K7 => Ew::QtipV2K7 {
                    codes: q_bytes,
                    scales,
                    num_experts: n_experts,
                    out_dim,
                    in_dim,
                    group_shift,
                },
                MoeMatrixFormat::T16K2 => Ew::T16K2 {
                    codes: q_bytes,
                    scales,
                    num_experts: n_experts,
                    out_dim,
                    in_dim,
                    group_shift,
                },
                MoeMatrixFormat::T16K3 => Ew::T16K3 {
                    codes: q_bytes,
                    scales,
                    num_experts: n_experts,
                    out_dim,
                    in_dim,
                    group_shift,
                },
                MoeMatrixFormat::T16K4 => Ew::T16K4 {
                    codes: q_bytes,
                    scales,
                    num_experts: n_experts,
                    out_dim,
                    in_dim,
                    group_shift,
                },
                MoeMatrixFormat::T16K5 => Ew::T16K5 {
                    codes: q_bytes,
                    scales,
                    num_experts: n_experts,
                    out_dim,
                    in_dim,
                    group_shift,
                },
                MoeMatrixFormat::T16K6 => Ew::T16K6 {
                    codes: q_bytes,
                    scales,
                    num_experts: n_experts,
                    out_dim,
                    in_dim,
                    group_shift,
                },
                MoeMatrixFormat::T16K7 => Ew::T16K7 {
                    codes: q_bytes,
                    scales,
                    num_experts: n_experts,
                    out_dim,
                    in_dim,
                    group_shift,
                },
                MoeMatrixFormat::T16K8 => Ew::T16K8 {
                    codes: q_bytes,
                    scales,
                    num_experts: n_experts,
                    out_dim,
                    in_dim,
                    group_shift,
                },
                _ => unreachable!(),
            };
            Ok(ew)
        }
        MoeMatrixFormat::Nvfp4 => Ok(crate::dsv41::Dsv41ExpertWeight::Nvfp4 {
            weight: nvfp4_q,
            weight_scale: nvfp4_s,
            weight_scale_2: gs2,
            num_experts: n_experts,
            out_dim,
            in_dim,
        }),
        MoeMatrixFormat::Mxfp4 => {
            bail!("unsupported target MoE format Mxfp4 in DeepSeek-V4.1 packer")
        }
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "serializes all Dsv41ExpertWeight variants into StreamingShardWriter tensors"
)]
fn push_expert_weight_to_writer(
    ffn_prefix: &str,
    proj: &str,
    ew: crate::dsv41::Dsv41ExpertWeight,
    writer: &mut StreamingShardWriter,
) -> Result<()> {
    use crate::dsv41::Dsv41ExpertWeight as Ew;
    match ew {
        Ew::Nvfp4 {
            weight,
            weight_scale,
            weight_scale_2,
            num_experts,
            out_dim,
            in_dim,
        } => {
            let gs2_bytes: Vec<u8> = weight_scale_2
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            writer.push(
                format!("{ffn_prefix}.experts.{proj}.weight"),
                "U8".to_owned(),
                vec![num_experts, out_dim, in_dim / 2],
                weight,
            );
            writer.push(
                format!("{ffn_prefix}.experts.{proj}.weight_scale"),
                "F8_E4M3".to_owned(),
                vec![num_experts, out_dim, in_dim / 16],
                weight_scale,
            );
            writer.push(
                format!("{ffn_prefix}.experts.{proj}.weight_scale_2"),
                "F32".to_owned(),
                vec![num_experts],
                gs2_bytes,
            );
        }
        Ew::AbsVq4d256 {
            codes,
            scales,
            num_experts,
            out_dim,
            in_dim,
            group_shift,
        }
        | Ew::AbsVq4096 {
            codes,
            scales,
            num_experts,
            out_dim,
            in_dim,
            group_shift,
        }
        | Ew::AbsVq8d256 {
            codes,
            scales,
            num_experts,
            out_dim,
            in_dim,
            group_shift,
        }
        | Ew::AbsVq8d16 {
            codes,
            scales,
            num_experts,
            out_dim,
            in_dim,
            group_shift,
        }
        | Ew::QtipV2K3 {
            codes,
            scales,
            num_experts,
            out_dim,
            in_dim,
            group_shift,
        }
        | Ew::QtipV2K4 {
            codes,
            scales,
            num_experts,
            out_dim,
            in_dim,
            group_shift,
        }
        | Ew::QtipV2K5 {
            codes,
            scales,
            num_experts,
            out_dim,
            in_dim,
            group_shift,
        }
        | Ew::QtipV2K6 {
            codes,
            scales,
            num_experts,
            out_dim,
            in_dim,
            group_shift,
        }
        | Ew::QtipV2K7 {
            codes,
            scales,
            num_experts,
            out_dim,
            in_dim,
            group_shift,
        }
        | Ew::T16K2 {
            codes,
            scales,
            num_experts,
            out_dim,
            in_dim,
            group_shift,
        }
        | Ew::T16K3 {
            codes,
            scales,
            num_experts,
            out_dim,
            in_dim,
            group_shift,
        }
        | Ew::T16K4 {
            codes,
            scales,
            num_experts,
            out_dim,
            in_dim,
            group_shift,
        }
        | Ew::T16K5 {
            codes,
            scales,
            num_experts,
            out_dim,
            in_dim,
            group_shift,
        }
        | Ew::T16K6 {
            codes,
            scales,
            num_experts,
            out_dim,
            in_dim,
            group_shift,
        }
        | Ew::T16K7 {
            codes,
            scales,
            num_experts,
            out_dim,
            in_dim,
            group_shift,
        }
        | Ew::T16K8 {
            codes,
            scales,
            num_experts,
            out_dim,
            in_dim,
            group_shift,
        } => {
            let row_code_bytes = codes.len() / (num_experts * out_dim).max(1);
            let s_bytes: Vec<u8> = scales.iter().flat_map(|v| v.to_le_bytes()).collect();
            writer.push(
                format!("{ffn_prefix}.experts.{proj}.weight"),
                "U8".to_owned(),
                vec![num_experts, out_dim, row_code_bytes],
                codes,
            );
            writer.push(
                format!("{ffn_prefix}.experts.{proj}.scale"),
                "F16".to_owned(),
                vec![num_experts, out_dim, in_dim >> group_shift],
                s_bytes,
            );
        }
        Ew::Bf16 { .. } | Ew::Mxfp4 { .. } => {
            bail!("unsupported expert weight variant in DeepSeek-V4.1 packer")
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Ultra-Light DFly-2 Dense FP8-B32 UE8M0 + Optional AbsVQ Expert Packer
// ---------------------------------------------------------------------------

/// Manifest format identifier stored in `siphon_dfly2_quant.json`.
pub const DFLY2_MANIFEST_FORMAT: &str = "siphon-dfly2-v1";
/// Manifest filename written into packed DFly-2 output directories.
pub const DFLY2_MANIFEST_FILENAME: &str = "siphon_dfly2_quant.json";
/// Default element-count threshold (`1,048,576` elements = `2 MiB` BF16) above which 2D `BF16`
/// DFly-2 linear weights with `cols % 32 == 0` are quantized to FP8-E4M3 block-32×32 UE8M0.
pub const DFLY2_DEFAULT_FP8_MIN_NUMEL: usize = 1_048_576;

/// Configuration controlling [`pack_dfly2_dir_with_config`] and [`pack_dfly2_dir`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Dfly2QuantConfig {
    /// Minimum element count (`rows * cols`) for a 2D `BF16` linear `*.weight` matrix
    /// (with `cols % 32 == 0`) to be quantized to FP8-E4M3 block-32×32 UE8M0.
    pub dense_fp8_min_numel: usize,
    /// When `true`, converts MXFP4 routed experts (`*.ffn.experts.{E}.w{1,2,3}.{weight,scale}`)
    /// into contiguous `AbsVq4d256` slabs (`~25–28%` smaller footprint than MXFP4).
    pub quantize_experts_absvq: bool,
    /// Log2 scale group size for optional `AbsVq4d256` expert quantization (`8` = g256).
    pub absvq_group_shift: u32,
}

impl Default for Dfly2QuantConfig {
    fn default() -> Self {
        Self {
            dense_fp8_min_numel: DFLY2_DEFAULT_FP8_MIN_NUMEL,
            quantize_experts_absvq: false,
            absvq_group_shift: 8,
        }
    }
}

impl Dfly2QuantConfig {
    /// Dense FP8-E4M3 block-32 UE8M0 quantization only (preserves MXFP4 experts verbatim).
    #[must_use]
    pub const fn dense_fp8_only() -> Self {
        Self {
            dense_fp8_min_numel: DFLY2_DEFAULT_FP8_MIN_NUMEL,
            quantize_experts_absvq: false,
            absvq_group_shift: 8,
        }
    }

    /// Dense FP8-E4M3 block-32 UE8M0 quantization plus `AbsVq4d256` (g256) routed experts.
    #[must_use]
    pub const fn dense_fp8_with_absvq() -> Self {
        Self {
            dense_fp8_min_numel: DFLY2_DEFAULT_FP8_MIN_NUMEL,
            quantize_experts_absvq: true,
            absvq_group_shift: 8,
        }
    }
}

/// Manifest written to `siphon_dfly2_quant.json` describing a packed DFly-2 drafter directory.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Dfly2QuantManifest {
    /// Format version tag (`"siphon-dfly2-v1"`).
    pub format: String,
    /// Dense linear quantization format (`"fp8_e4m3_b32_ue8m0"`).
    pub dense_format: String,
    /// Scale tensor suffix paired with each quantized `{prefix}.weight` (`"scale"` — consumed
    /// natively by `Dsv41LinearWeight::Fp8B32Ue8m0` and `laminar_gemm_fp8_b32_ue8m0_bf16`).
    pub dense_scale_suffix: String,
    /// 2D block tiling `(rows, cols)` sharing one UE8M0 scale byte (`[32, 32]`).
    pub dense_block_size: [usize; 2],
    /// Minimum element count threshold applied when selecting dense BF16 matrices.
    pub dense_fp8_min_numel: usize,
    /// Routed expert format (`"mxfp4"` or `"absvq4d256"`).
    pub experts_format: String,
    /// Log2 scale group size when `experts_format == "absvq4d256"`.
    #[serde(default)]
    pub absvq_group_shift: Option<u32>,
    /// Whether routed experts are stored as contiguous per-layer slabs.
    pub contiguous_moe_slabs: bool,
    /// Sorted list of dense weight tensor names quantized to FP8-B32 UE8M0.
    pub quantized_dense_tensors: Vec<String>,
    /// Count of quantized dense linear matrices.
    pub num_quantized_dense: usize,
    /// Total original BF16 bytes across quantized dense matrices.
    pub dense_bf16_bytes_before: u64,
    /// Total packed FP8 + UE8M0 scale bytes across quantized dense matrices.
    pub dense_fp8_bytes_after: u64,
    /// Mean SQNR (dB) across all quantized dense matrices.
    pub mean_dense_sqnr_db: f64,
    /// Minimum SQNR (dB) across all quantized dense matrices.
    pub min_dense_sqnr_db: f64,
    /// Total source routed-expert bytes processed.
    pub expert_bytes_before: u64,
    /// Total output routed-expert bytes written.
    pub expert_bytes_after: u64,
}

impl Dfly2QuantManifest {
    /// Loads `siphon_dfly2_quant.json` from `model_dir`, returning `Ok(None)` if absent.
    pub fn load_optional(model_dir: &Path) -> Result<Option<Self>> {
        let path = model_dir.join(DFLY2_MANIFEST_FILENAME);
        if !path.is_file() {
            return Ok(None);
        }
        Self::load(model_dir).map(Some)
    }

    /// Loads and validates `siphon_dfly2_quant.json` from `model_dir`.
    pub fn load(model_dir: &Path) -> Result<Self> {
        let path = model_dir.join(DFLY2_MANIFEST_FILENAME);
        let text =
            fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
        let parsed: Self =
            serde_json::from_str(&text).with_context(|| format!("parsing {}", path.display()))?;
        ensure!(
            parsed.format == DFLY2_MANIFEST_FORMAT,
            "unsupported DFly-2 quant manifest format `{}` (expected `{DFLY2_MANIFEST_FORMAT}`)",
            parsed.format
        );
        Ok(parsed)
    }
}

/// Summary returned by [`pack_dfly2_dir`] and [`pack_dfly2_dir_with_config`].
#[derive(Debug, Clone)]
pub struct Dfly2PackSummary {
    /// Number of `.safetensors` output shards written.
    pub num_shards: usize,
    /// Total tensors recorded in `model.safetensors.index.json`.
    pub num_tensors: usize,
    /// Number of 2D BF16 dense matrices quantized to FP8-E4M3 block-32×32 UE8M0.
    pub num_quantized_dense: usize,
    /// Number of contiguous `AbsVq4d256` routed-expert slabs written (`0` if MXFP4 kept verbatim).
    pub num_absvq_expert_slabs: usize,
    /// Total source tensor bytes across the input DFly-2 directory.
    pub src_total_bytes: u64,
    /// Total output tensor bytes written to `dst_dir`.
    pub dst_total_bytes: u64,
    /// Original BF16 byte footprint of quantized dense matrices.
    pub dense_bf16_bytes_before: u64,
    /// Packed FP8 + UE8M0 scale byte footprint of quantized dense matrices.
    pub dense_fp8_bytes_after: u64,
    /// Mean SQNR (dB) across quantized dense matrices (`0.0` if none quantized).
    pub mean_dense_sqnr_db: f64,
    /// Minimum SQNR (dB) across quantized dense matrices (`0.0` if none quantized).
    pub min_dense_sqnr_db: f64,
    /// Elapsed wall-clock seconds.
    pub elapsed_secs: f64,
}

/// Quantizes a row-major 2D `BF16` matrix (`[rows, cols]`, `cols % 32 == 0`) into DeepSeek-V4.1's
/// native **FP8-E4M3 block-32×32 UE8M0** format consumed directly by
/// `laminar_gemm_fp8_b32_ue8m0_bf16` (`weight`: `F8_E4M3 [rows, cols]`, `scale`: `F8_E8M0
/// [ceil(rows/32), cols/32]`).
///
/// Returns `(fp8_weights, ue8m0_scales, sqnr_db)`.
pub fn quantize_bf16_to_fp8_b32_ue8m0(
    bf16_bytes: &[u8],
    rows: usize,
    cols: usize,
) -> Result<(Vec<u8>, Vec<u8>, f64)> {
    ensure!(
        rows > 0 && cols > 0 && cols.is_multiple_of(32),
        "quantize_bf16_to_fp8_b32_ue8m0 requires rows > 0 and cols > 0 multiple of 32 \
         (got [{rows}, {cols}])"
    );
    let expected_bytes = rows
        .checked_mul(cols)
        .and_then(|n| n.checked_mul(2))
        .ok_or_else(|| anyhow::anyhow!("BF16 byte size overflow for [{rows}, {cols}]"))?;
    ensure!(
        bf16_bytes.len() == expected_bytes,
        "BF16 buffer len ({}) != rows * cols * 2 ({expected_bytes})",
        bf16_bytes.len()
    );

    let s_rows = rows.div_ceil(32);
    let s_cols = cols / 32;
    let mut fp8_weights = vec![0u8; rows * cols];
    let mut ue8m0_scales = vec![127u8; s_rows * s_cols];
    let bf16_chunks = bf16_bytes.as_chunks::<2>().0;

    let mut sig_energy = 0.0_f64;
    let mut err_energy = 0.0_f64;

    for rb in 0..s_rows {
        let r0 = rb * 32;
        let r1 = (r0 + 32).min(rows);
        for cb in 0..s_cols {
            let c0 = cb * 32;
            let c1 = c0 + 32;

            // Pass 1: find 32x32 block absmax.
            let mut absmax = 0.0_f32;
            for r in r0..r1 {
                let row_off = r * cols;
                for c in c0..c1 {
                    let v = bf16_bits_to_f32(u16::from_le_bytes(bf16_chunks[row_off + c]));
                    let a = v.abs();
                    if a.is_finite() && a > absmax {
                        absmax = a;
                    }
                }
            }

            // Choose smallest power-of-2 UE8M0 scale = 2^e >= absmax / 448.0 so max |v / sc| <= 448.
            let (scale_byte, scale_f32, inv_scale) = if absmax <= 0.0 {
                (127u8, 1.0_f32, 1.0_f32)
            } else {
                let raw_exp = (absmax / 448.0_f32).log2().ceil();
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "clamped exponent fits cleanly into i32"
                )]
                let e = (raw_exp as i32).clamp(-127, 127);
                #[expect(clippy::cast_sign_loss, reason = "e + 127 is strictly in 0..=254")]
                let sb = (e + 127) as u8;
                let sc = ue8m0_to_f32(sb);
                (sb, sc, 1.0_f32 / sc)
            };
            ue8m0_scales[rb * s_cols + cb] = scale_byte;

            // Pass 2: quantize to FP8-E4M3FN and accumulate exact SQNR against BF16 input.
            for r in r0..r1 {
                let row_off = r * cols;
                for c in c0..c1 {
                    let v = bf16_bits_to_f32(u16::from_le_bytes(bf16_chunks[row_off + c]));
                    let q = f32_to_fp8_e4m3(v * inv_scale);
                    fp8_weights[row_off + c] = q;
                    let recon = fp8_e4m3_to_f32(q) * scale_f32;
                    let vf = f64::from(v);
                    let df = vf - f64::from(recon);
                    sig_energy += vf * vf;
                    err_energy += df * df;
                }
            }
        }
    }

    let sqnr_db = if sig_energy <= 0.0 {
        f64::INFINITY
    } else if err_energy <= 1e-30 {
        120.0
    } else {
        10.0 * (sig_energy / err_energy).log10()
    };

    Ok((fp8_weights, ue8m0_scales, sqnr_db))
}

/// Dequantizes a block-32×32 FP8-E4M3 + UE8M0 matrix back to `f32` (matching
/// `Dsv41LinearWeight::Fp8B32Ue8m0` bit-for-bit).
pub fn dequantize_fp8_b32_ue8m0_to_f32(
    weight: &[u8],
    scale: &[u8],
    rows: usize,
    cols: usize,
) -> Result<Vec<f32>> {
    ensure!(
        weight.len() == rows * cols,
        "FP8 weight len ({}) != rows * cols ({})",
        weight.len(),
        rows * cols
    );
    let s_rows = rows.div_ceil(32);
    let s_cols = cols.div_ceil(32);
    ensure!(
        scale.len() == s_rows * s_cols,
        "UE8M0 scale len ({}) != ceil(rows/32) * ceil(cols/32) ({})",
        scale.len(),
        s_rows * s_cols
    );
    let mut out = vec![0.0_f32; rows * cols];
    for r in 0..rows {
        let s_row = (r / 32) * s_cols;
        let w_row = &weight[r * cols..(r + 1) * cols];
        let o_row = &mut out[r * cols..(r + 1) * cols];
        for c in 0..cols {
            let sc = ue8m0_to_f32(scale[s_row + c / 32]);
            o_row[c] = fp8_e4m3_to_f32(w_row[c]) * sc;
        }
    }
    Ok(out)
}

/// Parses a DFly-2 routed expert tensor name such as
/// `model.layers.<L>.ffn.experts.<E>.w{1,2,3}.{weight,scale}` (or without the `model.` prefix),
/// returning `(layer_prefix, expert_idx, proj, suffix)`.
fn parse_dfly2_expert_tensor(name: &str) -> Option<(String, usize, String, String)> {
    let marker = ".ffn.experts.";
    let idx = name.find(marker)?;
    let layer_prefix = &name[..idx];
    let rest = &name[idx + marker.len()..];
    let dot1 = rest.find('.')?;
    let expert_idx: usize = rest[..dot1].parse().ok()?;
    let after_e = &rest[dot1 + 1..];
    let dot2 = after_e.find('.')?;
    let proj = &after_e[..dot2];
    if !matches!(proj, "w1" | "w2" | "w3") {
        return None;
    }
    let suffix = &after_e[dot2 + 1..];
    if !matches!(suffix, "weight" | "scale") {
        return None;
    }
    Some((
        layer_prefix.to_owned(),
        expert_idx,
        proj.to_owned(),
        suffix.to_owned(),
    ))
}

/// Packs a DFly-2 drafter directory (`AngelSlim/DS-V4.1-Flash-DFly2-B6`) with default FP8-B32
/// UE8M0 dense quantization (`numel >= 1_048_576`, `cols % 32 == 0`) and optional `AbsVq4d256`
/// routed-expert quantization (`quantize_experts_absvq`).
///
/// Cuts DFly-2 dense memory traffic by **`2.0×`** (`~1.616 GB -> 0.81 GB`) with **`> 30 dB` SQNR**
/// in the exact `{prefix}.weight` (`F8_E4M3`) + `{prefix}.scale` (`F8_E8M0`) layout consumed
/// natively by `Dsv41LinearWeight::Fp8B32Ue8m0` and `laminar_gemm_fp8_b32_ue8m0_bf16`.
pub fn pack_dfly2_dir(
    src_dir: &Path,
    dst_dir: &Path,
    quantize_experts_absvq: bool,
) -> Result<Dfly2PackSummary> {
    let cfg = Dfly2QuantConfig {
        quantize_experts_absvq,
        ..Dfly2QuantConfig::default()
    };
    pack_dfly2_dir_with_config(src_dir, dst_dir, &cfg)
}

/// Packs a DFly-2 drafter directory using an explicit [`Dfly2QuantConfig`].
#[expect(
    clippy::too_many_lines,
    reason = "streams dense FP8-B32 UE8M0 quantization, verbatim small tensors, optional MXFP4->AbsVq4d256 expert slabs, index, config, and manifest"
)]
pub fn pack_dfly2_dir_with_config(
    src_dir: &Path,
    dst_dir: &Path,
    cfg: &Dfly2QuantConfig,
) -> Result<Dfly2PackSummary> {
    let t0 = Instant::now();
    let src_index = StreamingSourceIndex::open(src_dir)?;
    let mut writer = StreamingShardWriter::new(dst_dir)?;
    let mut pool = ShardReaderPool::new();

    // Group MXFP4 routed experts if `quantize_experts_absvq` is requested.
    let mut expert_groups: BTreeMap<(String, String), BTreeMap<(usize, String), String>> =
        BTreeMap::new();
    let mut handled_expert_keys: BTreeSet<String> = BTreeSet::new();
    let mut src_total_bytes = 0u64;

    for (name, loc) in &src_index.tensors {
        src_total_bytes += loc.byte_len as u64;
        if let Some((layer_prefix, e, proj, suffix)) = parse_dfly2_expert_tensor(name)
            && cfg.quantize_experts_absvq
        {
            expert_groups
                .entry((layer_prefix, proj))
                .or_default()
                .insert((e, suffix), name.clone());
            handled_expert_keys.insert(name.clone());
        }
    }

    let mut quantized_dense_tensors: Vec<String> = Vec::new();
    let mut dense_bf16_bytes_before = 0u64;
    let mut dense_fp8_bytes_after = 0u64;
    let mut sqnr_sum = 0.0_f64;
    let mut min_dense_sqnr_db = f64::INFINITY;
    let mut expert_bytes_before = 0u64;
    let mut expert_bytes_after = 0u64;

    // 1. Stream all non-AbsVQ-grouped tensors: quantize qualifying 2D BF16 linears to FP8-B32
    //    UE8M0 and copy small tensors / norms / biases / verbatim MXFP4 experts unchanged.
    for (name, loc) in &src_index.tensors {
        if handled_expert_keys.contains(name) {
            continue;
        }
        let is_mxfp4_expert = parse_dfly2_expert_tensor(name).is_some();
        if is_mxfp4_expert {
            expert_bytes_before += loc.byte_len as u64;
            expert_bytes_after += loc.byte_len as u64;
        }

        let is_excluded_name = matches!(
            name.as_str(),
            "embed.weight"
                | "model.embed.weight"
                | "model.embed_tokens.weight"
                | "head.weight"
                | "lm_head.weight"
        );
        let maybe_prefix = name.strip_suffix(".weight");
        let qualifies_dense_fp8 = !is_mxfp4_expert
            && !is_excluded_name
            && loc.dtype == "BF16"
            && loc.shape.len() == 2
            && loc.shape[0] > 0
            && loc.shape[1] > 0
            && loc.shape[1].is_multiple_of(32)
            && loc.shape[0].saturating_mul(loc.shape[1]) >= cfg.dense_fp8_min_numel
            && maybe_prefix.is_some_and(|p| !src_index.tensors.contains_key(&format!("{p}.scale")));

        if qualifies_dense_fp8 {
            let prefix = maybe_prefix.expect("checked is_some");
            let rows = loc.shape[0];
            let cols = loc.shape[1];
            let bf16_bytes = pool.read_tensor_bytes(loc)?;
            let (fp8_q, ue8m0_s, sqnr_db) = quantize_bf16_to_fp8_b32_ue8m0(&bf16_bytes, rows, cols)
                .with_context(|| format!("quantizing DFly-2 dense weight `{name}`"))?;

            dense_bf16_bytes_before += bf16_bytes.len() as u64;
            dense_fp8_bytes_after += (fp8_q.len() + ue8m0_s.len()) as u64;
            if sqnr_db.is_finite() {
                sqnr_sum += sqnr_db;
                min_dense_sqnr_db = min_dense_sqnr_db.min(sqnr_db);
            }
            quantized_dense_tensors.push(name.clone());

            writer.push_with_limit(
                name.clone(),
                "F8_E4M3".to_owned(),
                vec![rows, cols],
                fp8_q,
                MAX_MISC_SHARD_BYTES,
            )?;
            writer.push_with_limit(
                format!("{prefix}.scale"),
                "F8_E8M0".to_owned(),
                vec![rows.div_ceil(32), cols / 32],
                ue8m0_s,
                MAX_MISC_SHARD_BYTES,
            )?;
        } else {
            let data = pool.read_tensor_bytes(loc)?;
            writer.push_with_limit(
                name.clone(),
                loc.dtype.clone(),
                loc.shape.clone(),
                data,
                MAX_MISC_SHARD_BYTES,
            )?;
        }
    }

    // 2. Optional MXFP4 -> AbsVq4d256 contiguous routed-expert slab conversion.
    let mut num_absvq_expert_slabs = 0usize;
    if cfg.quantize_experts_absvq {
        for ((layer_prefix, proj), exp_map) in &expert_groups {
            let n_experts = exp_map.keys().map(|(e, _)| *e).max().map_or(0, |m| m + 1);
            ensure!(
                n_experts > 0,
                "{layer_prefix}.{proj}: empty DFly-2 expert group"
            );
            let first_w_key = exp_map
                .get(&(0, "weight".to_owned()))
                .ok_or_else(|| anyhow::anyhow!("{layer_prefix}.{proj}: missing expert 0 weight"))?;
            let first_w_loc = &src_index.tensors[first_w_key];
            ensure!(
                first_w_loc.shape.len() == 2,
                "{first_w_key} must be 2D (got {:?})",
                first_w_loc.shape
            );
            let out_dim = first_w_loc.shape[0];
            let packed_k = first_w_loc.shape[1];
            let in_dim = packed_k * 2;
            let s_cols = in_dim / 32;
            ensure!(
                in_dim.is_multiple_of(256),
                "{layer_prefix}.{proj}: in_dim ({in_dim}) must be a multiple of 256 for AbsVq4d256"
            );

            let q_stride = out_dim * packed_k;
            let s_stride = out_dim * s_cols;
            let mut mxfp4_q = vec![0u8; n_experts * q_stride];
            let mut mxfp4_s = vec![0u8; n_experts * s_stride];

            for e in 0..n_experts {
                let wk = exp_map.get(&(e, "weight".to_owned())).ok_or_else(|| {
                    anyhow::anyhow!("{layer_prefix}.{proj}: missing expert {e} weight")
                })?;
                let sk = exp_map.get(&(e, "scale".to_owned())).ok_or_else(|| {
                    anyhow::anyhow!("{layer_prefix}.{proj}: missing expert {e} scale")
                })?;
                let weight_loc = &src_index.tensors[wk];
                let scale_loc = &src_index.tensors[sk];
                ensure!(
                    weight_loc.shape == [out_dim, packed_k],
                    "{wk} shape {:?} != [{out_dim}, {packed_k}]",
                    weight_loc.shape
                );
                ensure!(
                    scale_loc.shape == [out_dim, s_cols],
                    "{sk} shape {:?} != [{out_dim}, {s_cols}]",
                    scale_loc.shape
                );
                expert_bytes_before += (weight_loc.byte_len + scale_loc.byte_len) as u64;
                pool.read_tensor_into(weight_loc, &mut mxfp4_q[e * q_stride..(e + 1) * q_stride])?;
                pool.read_tensor_into(scale_loc, &mut mxfp4_s[e * s_stride..(e + 1) * s_stride])?;
            }

            let (q_bytes, s_bytes) = quantize_mxfp4_slab_to_absvq4d256(
                &mxfp4_q,
                &mxfp4_s,
                n_experts * out_dim,
                in_dim,
                cfg.absvq_group_shift,
            );
            expert_bytes_after += (q_bytes.len() + s_bytes.len()) as u64;

            writer.push_with_limit(
                format!("{layer_prefix}.ffn.experts.{proj}.weight"),
                "U8".to_owned(),
                vec![n_experts, out_dim, (in_dim / 256) * 96],
                q_bytes,
                MAX_MISC_SHARD_BYTES,
            )?;
            writer.push_with_limit(
                format!("{layer_prefix}.ffn.experts.{proj}.scale"),
                "F16".to_owned(),
                vec![n_experts, out_dim, in_dim >> cfg.absvq_group_shift],
                s_bytes,
                MAX_MISC_SHARD_BYTES,
            )?;
            num_absvq_expert_slabs += 1;
        }
    }

    let (num_shards, num_tensors, dst_total_bytes) = writer.finish()?;
    let num_quantized_dense = quantized_dense_tensors.len();
    let (mean_dense_sqnr_db, min_dense_sqnr_db) = if num_quantized_dense == 0 {
        (0.0, 0.0)
    } else {
        let min_val = if min_dense_sqnr_db.is_finite() {
            min_dense_sqnr_db
        } else {
            120.0
        };
        (sqnr_sum / (num_quantized_dense as f64), min_val)
    };

    let manifest = Dfly2QuantManifest {
        format: DFLY2_MANIFEST_FORMAT.to_owned(),
        dense_format: "fp8_e4m3_b32_ue8m0".to_owned(),
        dense_scale_suffix: "scale".to_owned(),
        dense_block_size: [32, 32],
        dense_fp8_min_numel: cfg.dense_fp8_min_numel,
        experts_format: if cfg.quantize_experts_absvq && num_absvq_expert_slabs > 0 {
            "absvq4d256".to_owned()
        } else {
            "mxfp4".to_owned()
        },
        absvq_group_shift: (cfg.quantize_experts_absvq && num_absvq_expert_slabs > 0)
            .then_some(cfg.absvq_group_shift),
        contiguous_moe_slabs: cfg.quantize_experts_absvq && num_absvq_expert_slabs > 0,
        quantized_dense_tensors,
        num_quantized_dense,
        dense_bf16_bytes_before,
        dense_fp8_bytes_after,
        mean_dense_sqnr_db,
        min_dense_sqnr_db,
        expert_bytes_before,
        expert_bytes_after,
    };
    fs::write(
        dst_dir.join(DFLY2_MANIFEST_FILENAME),
        serde_json::to_string_pretty(&manifest)?,
    )?;
    copy_metadata_assets(src_dir, dst_dir)?;

    Ok(Dfly2PackSummary {
        num_shards,
        num_tensors,
        num_quantized_dense,
        num_absvq_expert_slabs,
        src_total_bytes,
        dst_total_bytes,
        dense_bf16_bytes_before,
        dense_fp8_bytes_after,
        mean_dense_sqnr_db,
        min_dense_sqnr_db,
        elapsed_secs: t0.elapsed().as_secs_f64(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engram::EngramDiskStore;

    fn write_test_shard(path: &Path, tensors: &[(&str, &str, Vec<usize>, Vec<u8>)]) {
        let mut hdr = serde_json::Map::new();
        let mut offset = 0usize;
        for (name, dtype, shape, data) in tensors {
            let end = offset + data.len();
            hdr.insert(
                (*name).to_owned(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [offset, end],
                }),
            );
            offset = end;
        }
        let mut hdr_bytes = serde_json::to_vec(&Value::Object(hdr)).unwrap();
        while !hdr_bytes.len().is_multiple_of(8) {
            hdr_bytes.push(b' ');
        }
        let mut f = File::create(path).unwrap();
        f.write_all(&(hdr_bytes.len() as u64).to_le_bytes())
            .unwrap();
        f.write_all(&hdr_bytes).unwrap();
        for (_, _, _, data) in tensors {
            f.write_all(data).unwrap();
        }
        f.flush().unwrap();
    }

    /// Synthesizes a tiny 4-layer, 2-expert DeepSeek-V4.1 checkpoint (hidden=256, moe_inter=256,
    /// engram on layer 1, MTP on mtp.0, vision stub, FP8-32x32-UE8M0 dense + ModelOpt NVFP4 experts).
    #[expect(
        clippy::too_many_lines,
        reason = "builds a complete multi-shard synthetic DeepSeek-V4.1 fixture covering vision, embed, 4 layers, head, MTP, and Engram"
    )]
    fn create_synthetic_dsv41_checkpoint(dir: &Path) {
        let hidden = 256usize;
        let moe_inter = 256usize;
        let vocab = 32usize;
        let n_layers = 4usize;
        let n_experts = 2usize;

        let mut weight_map = BTreeMap::new();
        let mut add_shard = |fname: &str, tensors: Vec<(&str, &str, Vec<usize>, Vec<u8>)>| {
            let owned_names: Vec<String> = tensors.iter().map(|t| t.0.to_owned()).collect();
            write_test_shard(&dir.join(fname), &tensors);
            for n in owned_names {
                weight_map.insert(n, fname.to_owned());
            }
        };

        // Shard 1: vision
        add_shard(
            "model-00001-of-00009.safetensors",
            vec![("vision.norm.weight", "BF16", vec![64], vec![0x80u8; 128])],
        );
        // Shard 2: embed
        add_shard(
            "model-00002-of-00009.safetensors",
            vec![
                (
                    "embed.weight",
                    "BF16",
                    vec![vocab, hidden],
                    vec![0x3Fu8; vocab * hidden * 2],
                ),
                (
                    "image_start",
                    "BF16",
                    vec![hidden],
                    vec![0x00u8; hidden * 2],
                ),
            ],
        );

        // Shards 3..6: layers 0..4
        for l in 0..n_layers {
            let mut ts: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
            // Untouched FP8 + UE8M0 dense attention & shared experts + BF16 norm + F32 mHC
            ts.push((
                format!("layers.{l}.attn_norm.weight"),
                "BF16",
                vec![hidden],
                vec![0x80u8; hidden * 2],
            ));
            ts.push((
                format!("layers.{l}.attn.wq_a.weight"),
                "F8_E4M3",
                vec![64, hidden],
                vec![0x38u8; 64 * hidden],
            ));
            ts.push((
                format!("layers.{l}.attn.wq_a.scale"),
                "F8_E8M0",
                vec![2, hidden / 32],
                vec![127u8; 2 * (hidden / 32)],
            ));
            ts.push((
                format!("layers.{l}.hc_attn_base"),
                "F32",
                vec![24],
                vec![0u8; 24 * 4],
            ));
            ts.push((
                format!("layers.{l}.ffn.gate.weight"),
                "BF16",
                vec![n_experts, hidden],
                vec![0x3Cu8; n_experts * hidden * 2],
            ));
            ts.push((
                format!("layers.{l}.ffn.shared_experts.w1.weight"),
                "F8_E4M3",
                vec![moe_inter, hidden],
                vec![0x38u8; moe_inter * hidden],
            ));
            ts.push((
                format!("layers.{l}.ffn.shared_experts.w1.scale"),
                "F8_E8M0",
                vec![moe_inter / 32, hidden / 32],
                vec![127u8; (moe_inter / 32) * (hidden / 32)],
            ));

            // Routed NVFP4 experts
            for e in 0..n_experts {
                for (proj, rows, cols) in [
                    ("w1", moe_inter, hidden),
                    ("w3", moe_inter, hidden),
                    ("w2", hidden, moe_inter),
                ] {
                    let q_val = ((l * 17 + e * 5 + 3) & 0x77) as u8;
                    ts.push((
                        format!("layers.{l}.ffn.experts.{e}.{proj}.weight"),
                        "U8",
                        vec![rows, cols / 2],
                        vec![q_val; rows * (cols / 2)],
                    ));
                    ts.push((
                        format!("layers.{l}.ffn.experts.{e}.{proj}.weight_scale"),
                        "F8_E4M3",
                        vec![rows, cols / 16],
                        vec![0x38u8; rows * (cols / 16)],
                    ));
                    let gs2 = 0.5f32 + 0.25 * (e as f32);
                    ts.push((
                        format!("layers.{l}.ffn.experts.{e}.{proj}.weight_scale_2"),
                        "F32",
                        vec![],
                        gs2.to_le_bytes().to_vec(),
                    ));
                    ts.push((
                        format!("layers.{l}.ffn.experts.{e}.{proj}.input_scale"),
                        "F32",
                        vec![],
                        1.0f32.to_le_bytes().to_vec(),
                    ));
                }
            }

            let fname = format!("model-{:05}-of-00009.safetensors", l + 3);
            let refs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = ts
                .iter()
                .map(|(n, d, s, b)| (n.as_str(), *d, s.clone(), b.clone()))
                .collect();
            add_shard(&fname, refs);
        }

        // Shard 7: head + norm
        add_shard(
            "model-00007-of-00009.safetensors",
            vec![
                (
                    "norm.weight",
                    "BF16",
                    vec![hidden],
                    vec![0x80u8; hidden * 2],
                ),
                (
                    "head.weight",
                    "BF16",
                    vec![vocab, hidden],
                    vec![0x3Fu8; vocab * hidden * 2],
                ),
            ],
        );
        // Shard 8: MTP/DSpark
        add_shard(
            "model-00008-of-00009.safetensors",
            vec![
                (
                    "mtp.0.attn_norm.weight",
                    "BF16",
                    vec![hidden],
                    vec![0x80u8; hidden * 2],
                ),
                (
                    "mtp.0.main_proj.weight",
                    "F8_E4M3",
                    vec![hidden, hidden],
                    vec![0x38u8; hidden * hidden],
                ),
            ],
        );
        // Shard 9: Engram layer 1 (MXFP4)
        add_shard(
            "model-00009-of-00009.safetensors",
            vec![
                (
                    "layers.1.engram.embed.weight",
                    "U8",
                    vec![16, 32],
                    vec![0x22u8; 16 * 32],
                ),
                (
                    "layers.1.engram.embed.scale",
                    "F8_E8M0",
                    vec![16, 2],
                    vec![127u8; 16 * 2],
                ),
                (
                    "layers.1.engram.q_weight",
                    "BF16",
                    vec![4, hidden],
                    vec![0x80u8; 4 * hidden * 2],
                ),
            ],
        );

        let index = serde_json::json!({
            "metadata": { "total_size": 0 },
            "weight_map": weight_map,
        });
        fs::write(
            dir.join("model.safetensors.index.json"),
            serde_json::to_string_pretty(&index).unwrap(),
        )
        .unwrap();
        fs::write(
            dir.join("config.json"),
            r#"{"model_type":"deepseek_v41","text_config":{"num_hidden_layers":4,"hidden_size":256}}"#,
        )
        .unwrap();
        fs::write(dir.join("tokenizer.json"), r#"{"model":{"vocab":{"a":0}}}"#).unwrap();
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies full pack (Spark2x3Bpw), stage-0/stage-1 split (Spark2x29Bpw), lossless NVFP4 repack, EngramDiskStore symlink, and manifest round-trip"
    )]
    fn pack_dsv41_full_and_stage_split_and_manifest_roundtrip() {
        let src_tmp = tempfile::tempdir().unwrap();
        create_synthetic_dsv41_checkpoint(src_tmp.path());

        // 1. Full pack with Spark2x3Bpw (all AbsVq4d256 g256)
        let full_tmp = tempfile::tempdir().unwrap();
        let full_sum = pack_dsv41_checkpoint(
            src_tmp.path(),
            full_tmp.path(),
            &Dsv41PackOptions::full(Dsv41PackRecipe::Spark2x3Bpw),
        )
        .unwrap();
        assert_eq!(full_sum.recipe, Dsv41PackRecipe::Spark2x3Bpw);
        assert_eq!(full_sum.stage, None);
        assert_eq!(full_sum.num_engram_shards, 1);
        assert!(full_tmp.path().join("config.json").is_file());
        assert!(full_tmp.path().join("tokenizer.json").is_file());

        let full_manifest = Dsv41QuantManifest::load(full_tmp.path()).unwrap();
        assert_eq!(full_manifest.format, DSV41_MANIFEST_FORMAT);
        assert_eq!(full_manifest.recipe, Dsv41PackRecipe::Spark2x3Bpw);
        assert_eq!(full_manifest.moe_group_shift, 8);
        assert!(full_manifest.contiguous_moe_slabs);
        assert_eq!(full_manifest.layers.len(), 4);
        assert_eq!(full_manifest.layers[&0].w1, MoeMatrixFormat::AbsVq4d256);
        assert_eq!(full_manifest.layers[&0].w2, MoeMatrixFormat::AbsVq4d256);
        assert!(full_manifest.engram_shards.contains_key(&1));

        // Verify untouched FP8/UE8M0, MTP, and contiguous AbsVq4d256 slab shapes in index
        let full_idx = StreamingSourceIndex::open(full_tmp.path()).unwrap();
        assert_eq!(
            full_idx.tensors["layers.0.attn.wq_a.weight"].dtype,
            "F8_E4M3"
        );
        assert_eq!(
            full_idx.tensors["layers.0.attn.wq_a.scale"].dtype,
            "F8_E8M0"
        );
        assert!(full_idx.tensors.contains_key("mtp.0.main_proj.weight"));
        assert!(full_idx.tensors.contains_key("embed.weight"));
        assert!(full_idx.tensors.contains_key("head.weight"));
        assert_eq!(
            full_idx.tensors["layers.0.ffn.experts.w1.weight"].shape,
            vec![2, 256, 96]
        );
        assert_eq!(
            full_idx.tensors["layers.0.ffn.experts.w1.scale"].shape,
            vec![2, 256, 1]
        );

        // Verify EngramDiskStore can open directly from the packed directory via symlink!
        let engram_store =
            EngramDiskStore::open_from_dir(full_tmp.path(), &[1], 64 * 1024).unwrap();
        let row0 = engram_store.fetch_rows_bf16_vec(0, &[0]).unwrap();
        assert!((row0[0].to_f32() - 1.0).abs() < 1e-3);

        // 2. Stage-split pack with Spark2x29Bpw: Stage 0 = [0, 2), Stage 1 = [2, 4)
        let s0_tmp = tempfile::tempdir().unwrap();
        let s1_tmp = tempfile::tempdir().unwrap();

        let s0_sum = pack_dsv41_checkpoint(
            src_tmp.path(),
            s0_tmp.path(),
            &Dsv41PackOptions::for_stage(Dsv41PackRecipe::Spark2x29Bpw, 0, 2),
        )
        .unwrap();
        let s1_sum = pack_dsv41_checkpoint(
            src_tmp.path(),
            s1_tmp.path(),
            &Dsv41PackOptions::for_stage(Dsv41PackRecipe::Spark2x29Bpw, 2, 4),
        )
        .unwrap();
        assert_eq!(s0_sum.num_engram_shards, 1);
        assert_eq!(s1_sum.num_engram_shards, 0);

        let m0 = Dsv41QuantManifest::load(s0_tmp.path()).unwrap();
        let m1 = Dsv41QuantManifest::load(s1_tmp.path()).unwrap();
        assert_eq!(m0.stage, Some((0, 2)));
        assert_eq!(m1.stage, Some((2, 4)));
        assert_eq!(m0.layers.keys().copied().collect::<Vec<_>>(), vec![0, 1]);
        assert_eq!(m1.layers.keys().copied().collect::<Vec<_>>(), vec![2, 3]);
        assert_eq!(m0.layers[&0].w1, MoeMatrixFormat::AbsVq4096);
        assert_eq!(m0.layers[&0].w3, MoeMatrixFormat::AbsVq4096);
        assert_eq!(m0.layers[&0].w2, MoeMatrixFormat::AbsVq4d256);

        let idx0 = StreamingSourceIndex::open(s0_tmp.path()).unwrap();
        assert!(idx0.tensors.contains_key("embed.weight"));
        assert!(idx0.tensors.contains_key("vision.norm.weight"));
        assert!(idx0.tensors.contains_key("layers.1.engram.embed.weight"));
        assert!(!idx0.tensors.contains_key("head.weight"));
        assert!(!idx0.tensors.contains_key("mtp.0.attn_norm.weight"));
        assert!(!idx0.tensors.contains_key("layers.2.attn_norm.weight"));
        assert_eq!(
            idx0.tensors["layers.0.ffn.experts.w1.weight"].shape,
            vec![2, 256, 80]
        );
        assert_eq!(
            idx0.tensors["layers.0.ffn.experts.w3.weight"].shape,
            vec![2, 256, 80]
        );
        assert_eq!(
            idx0.tensors["layers.0.ffn.experts.w2.weight"].shape,
            vec![2, 256, 96]
        );

        let idx1 = StreamingSourceIndex::open(s1_tmp.path()).unwrap();
        assert!(idx1.tensors.contains_key("embed.weight"));
        assert!(idx1.tensors.contains_key("head.weight"));
        assert!(idx1.tensors.contains_key("norm.weight"));
        assert!(idx1.tensors.contains_key("mtp.0.attn_norm.weight"));
        assert!(idx1.tensors.contains_key("layers.2.attn_norm.weight"));
        assert!(!idx1.tensors.contains_key("vision.norm.weight"));
        assert!(!idx1.tensors.contains_key("layers.0.attn_norm.weight"));
        assert!(!idx1.tensors.contains_key("layers.1.engram.embed.weight"));

        // 3. Lossless contiguous NVFP4 repack
        let nv_tmp = tempfile::tempdir().unwrap();
        pack_dsv41_checkpoint(
            src_tmp.path(),
            nv_tmp.path(),
            &Dsv41PackOptions::full(Dsv41PackRecipe::Nvfp4),
        )
        .unwrap();
        let nv_m = Dsv41QuantManifest::load(nv_tmp.path()).unwrap();
        assert_eq!(nv_m.recipe, Dsv41PackRecipe::Nvfp4);
        assert_eq!(nv_m.moe_group_shift, 4);
        let nv_idx = StreamingSourceIndex::open(nv_tmp.path()).unwrap();
        assert_eq!(
            nv_idx.tensors["layers.0.ffn.experts.w1.weight"].shape,
            vec![2, 256, 128]
        );
        assert_eq!(
            nv_idx.tensors["layers.0.ffn.experts.w1.weight_scale"].shape,
            vec![2, 256, 16]
        );
        assert_eq!(
            nv_idx.tensors["layers.0.ffn.experts.w1.weight_scale_2"].shape,
            vec![2]
        );

        // 4. Spark2xW2Nvfp4: w1/w3 = AbsVq4096, w2 = untouched native NVFP4
        let w2nv_tmp = tempfile::tempdir().unwrap();
        pack_dsv41_checkpoint(
            src_tmp.path(),
            w2nv_tmp.path(),
            &Dsv41PackOptions::full(Dsv41PackRecipe::Spark2xW2Nvfp4),
        )
        .unwrap();
        let w2nv_m = Dsv41QuantManifest::load(w2nv_tmp.path()).unwrap();
        assert_eq!(w2nv_m.recipe, Dsv41PackRecipe::Spark2xW2Nvfp4);
        assert_eq!(w2nv_m.moe_group_shift, 8);
        for l in 0..4 {
            assert_eq!(w2nv_m.layers[&l].w1, MoeMatrixFormat::AbsVq4096);
            assert_eq!(w2nv_m.layers[&l].w3, MoeMatrixFormat::AbsVq4096);
            assert_eq!(w2nv_m.layers[&l].w2, MoeMatrixFormat::Nvfp4);
        }
        let w2nv_idx = StreamingSourceIndex::open(w2nv_tmp.path()).unwrap();
        assert_eq!(
            w2nv_idx.tensors["layers.0.ffn.experts.w1.weight"].shape,
            vec![2, 256, 80]
        );
        assert_eq!(
            w2nv_idx.tensors["layers.0.ffn.experts.w2.weight"].shape,
            vec![2, 256, 128]
        );
        assert_eq!(
            w2nv_idx.tensors["layers.0.ffn.experts.w2.weight_scale"].shape,
            vec![2, 256, 16]
        );
        assert_eq!(
            w2nv_idx.tensors["layers.0.ffn.experts.w2.weight_scale_2"].shape,
            vec![2]
        );

        // 5. Spark2xBackHeavy: front half [0..2) w1/w3=AbsVq4096 w2=AbsVq4d256;
        //    back half [2..4) w1/w3=AbsVq4d256 w2=Nvfp4
        let bh_tmp = tempfile::tempdir().unwrap();
        pack_dsv41_checkpoint(
            src_tmp.path(),
            bh_tmp.path(),
            &Dsv41PackOptions::full(Dsv41PackRecipe::Spark2xBackHeavy),
        )
        .unwrap();
        let bh_m = Dsv41QuantManifest::load(bh_tmp.path()).unwrap();
        assert_eq!(bh_m.recipe, Dsv41PackRecipe::Spark2xBackHeavy);
        for l in 0..2 {
            assert_eq!(bh_m.layers[&l].w1, MoeMatrixFormat::AbsVq4096);
            assert_eq!(bh_m.layers[&l].w3, MoeMatrixFormat::AbsVq4096);
            assert_eq!(bh_m.layers[&l].w2, MoeMatrixFormat::AbsVq4d256);
        }
        for l in 2..4 {
            assert_eq!(bh_m.layers[&l].w1, MoeMatrixFormat::AbsVq4d256);
            assert_eq!(bh_m.layers[&l].w3, MoeMatrixFormat::AbsVq4d256);
            assert_eq!(bh_m.layers[&l].w2, MoeMatrixFormat::Nvfp4);
        }
        let bh_idx = StreamingSourceIndex::open(bh_tmp.path()).unwrap();
        assert_eq!(
            bh_idx.tensors["layers.1.ffn.experts.w1.weight"].shape,
            vec![2, 256, 80]
        );
        assert_eq!(
            bh_idx.tensors["layers.1.ffn.experts.w2.weight"].shape,
            vec![2, 256, 96]
        );
        assert_eq!(
            bh_idx.tensors["layers.2.ffn.experts.w1.weight"].shape,
            vec![2, 256, 96]
        );
        assert_eq!(
            bh_idx.tensors["layers.2.ffn.experts.w2.weight"].shape,
            vec![2, 256, 128]
        );
    }

    #[test]
    fn recipe_parse_aliases_roundtrip() {
        assert_eq!(
            Dsv41PackRecipe::parse("spark-2x-2.7bpw").unwrap(),
            Dsv41PackRecipe::Spark2x29Bpw
        );
        assert_eq!(
            Dsv41PackRecipe::parse("spark-2x-w2-nvfp4").unwrap(),
            Dsv41PackRecipe::Spark2xW2Nvfp4
        );
        assert_eq!(
            Dsv41PackRecipe::parse("spark-2x-backheavy").unwrap(),
            Dsv41PackRecipe::Spark2xBackHeavy
        );
    }

    #[cfg(any(target_os = "linux", target_os = "windows"))]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end GPU vs CPU SQNR parity check across 4D-256, 8D-4096, 8D-256, 8D-16, and group_shift=7,8"
    )]
    #[test]
    fn gpu_absvq_packer_matches_cpu_sqnr() {
        use crate::{
            absvq::{
                dequant_nvfp4_row, dequant_row_absvq4d256, dequant_row_absvq8d16,
                dequant_row_absvq256, dequant_row_absvq4096,
            },
            host_sampling::splitmix64_f32,
            nvfp4_host::fp8_e4m3_to_f32,
        };
        use half::f16;

        const E2M1_LUT: [f32; 16] = [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ];

        let n_experts = 4usize;
        let out_dim = 32usize;
        let in_dim = 512usize;
        let n_rows = n_experts * out_dim;
        let q_stride = in_dim / 2;
        let s_stride = in_dim / 16;

        // Synthesize realistic Gaussian NVFP4 weights across 4 experts with distinct gs2 scales.
        let mut rng = 0x51a0_c0de_1234_5678u64;
        let mut nvfp4_q = vec![0u8; n_rows * q_stride];
        let mut nvfp4_s = vec![0u8; n_rows * s_stride];
        let gs2 = vec![0.4f32, 0.85, 1.25, 0.6];
        let mut next_gauss = || -> f32 {
            let mut sum = 0.0f32;
            for _ in 0..12 {
                sum += splitmix64_f32(&mut rng);
            }
            sum - 6.0
        };
        let nearest_e2m1 = |v: f32| -> u8 {
            let mut best = 0u8;
            let mut best_d = f32::INFINITY;
            for (i, &c) in E2M1_LUT.iter().enumerate() {
                let d = (v - c).abs();
                if d < best_d {
                    best_d = d;
                    best = u8::try_from(i).unwrap_or(0);
                }
            }
            best
        };
        for r in 0..n_rows {
            let exp_gs = gs2[r / out_dim];
            for b in 0..s_stride {
                let mut blk = [0.0f32; 16];
                let mut amax = 0.0f32;
                for v in &mut blk {
                    *v = next_gauss() * exp_gs;
                    amax = amax.max(v.abs());
                }
                let target = (amax / (6.0 * exp_gs)).max(1e-4);
                let mut best_sb = 0x38u8;
                let mut best_diff = f32::INFINITY;
                for sb in 1u8..0x7Fu8 {
                    let diff = (fp8_e4m3_to_f32(sb) - target).abs();
                    if diff < best_diff {
                        best_diff = diff;
                        best_sb = sb;
                    }
                }
                nvfp4_s[r * s_stride + b] = best_sb;
                let inv_sc = 1.0 / (fp8_e4m3_to_f32(best_sb) * exp_gs).max(1e-12);
                for j in 0..8 {
                    let lo = nearest_e2m1(blk[j * 2] * inv_sc);
                    let hi = nearest_e2m1(blk[j * 2 + 1] * inv_sc);
                    nvfp4_q[r * q_stride + b * 8 + j] = lo | (hi << 4);
                }
            }
        }

        // Exact reference NVFP4 dequantized signal.
        let mut orig = vec![0.0f32; n_rows * in_dim];
        for r in 0..n_rows {
            let e = r / out_dim;
            dequant_nvfp4_row(
                &nvfp4_q[r * q_stride..(r + 1) * q_stride],
                &nvfp4_s[r * s_stride..(r + 1) * s_stride],
                gs2[e],
                &mut orig[r * in_dim..(r + 1) * in_dim],
            );
        }

        let compute_sqnr = |recon: &[f32]| -> f64 {
            let mut sig = 0.0f64;
            let mut err = 0.0f64;
            for (&o, &r) in orig.iter().zip(recon) {
                let ov = f64::from(o);
                let dv = ov - f64::from(r);
                sig += ov * ov;
                err += dv * dv;
            }
            10.0 * (sig / err.max(1e-18)).log10()
        };

        let packer = GpuAbsVqPacker::new(0).expect("GpuAbsVqPacker init");
        for group_shift in [8u32, 7u32] {
            let n_chunks = in_dim / 256;
            let row_scales = in_dim >> group_shift;

            // 1. AbsVQ-4D-256
            let (host_codes_4d, host_scales_4d) = quantize_nvfp4_slab_to_absvq4d256(
                &nvfp4_q,
                &nvfp4_s,
                &gs2,
                n_rows,
                in_dim,
                group_shift,
            );
            let (dev_codes_4d, dev_scales_4d) = packer
                .quantize_slab(
                    MoeMatrixFormat::AbsVq4d256,
                    &nvfp4_q,
                    &nvfp4_s,
                    &gs2,
                    n_experts,
                    out_dim,
                    in_dim,
                    group_shift,
                )
                .expect("GPU AbsVQ-4D-256 quant");
            assert_eq!(dev_codes_4d.len(), host_codes_4d.len());
            assert_eq!(dev_scales_4d.len(), host_scales_4d.len());
            let deq_4d = |q: &[u8], s: &[u8]| -> Vec<f32> {
                let s_f16: Vec<f16> = s
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| f16::from_bits(u16::from_le_bytes(*c)))
                    .collect();
                let mut out = Vec::with_capacity(n_rows * in_dim);
                for r in 0..n_rows {
                    out.extend_from_slice(&dequant_row_absvq4d256(
                        &q[r * n_chunks * 96..(r + 1) * n_chunks * 96],
                        &s_f16[r * row_scales..(r + 1) * row_scales],
                        ABSVQ_4D256_CB,
                        group_shift,
                    ));
                }
                out
            };
            let host_sqnr_4d = compute_sqnr(&deq_4d(&host_codes_4d, &host_scales_4d));
            let dev_sqnr_4d = compute_sqnr(&deq_4d(&dev_codes_4d, &dev_scales_4d));
            eprintln!(
                "[gpu_absvq_packer] 4D-256 (g{}): cpu_sqnr={host_sqnr_4d:.2} dB, gpu_sqnr={dev_sqnr_4d:.2} dB",
                1usize << group_shift
            );
            let min_4d_sqnr = if group_shift <= 7 { 16.0 } else { 15.8 };
            assert!(
                dev_sqnr_4d > min_4d_sqnr,
                "GPU AbsVQ-4D-256 SQNR {dev_sqnr_4d:.2} dB <= {min_4d_sqnr:.1} dB"
            );
            assert!(
                (dev_sqnr_4d - host_sqnr_4d).abs() < 0.05,
                "GPU vs CPU AbsVQ-4D-256 SQNR mismatch: gpu={dev_sqnr_4d:.2} cpu={host_sqnr_4d:.2}"
            );

            // 2. AbsVQ-8D-4096
            let (host_codes_8d, host_scales_8d) = quantize_nvfp4_slab_to_absvq4096(
                &nvfp4_q,
                &nvfp4_s,
                &gs2,
                n_rows,
                in_dim,
                group_shift,
            );
            let (dev_codes_8d, dev_scales_8d) = packer
                .quantize_slab(
                    MoeMatrixFormat::AbsVq4096,
                    &nvfp4_q,
                    &nvfp4_s,
                    &gs2,
                    n_experts,
                    out_dim,
                    in_dim,
                    group_shift,
                )
                .expect("GPU AbsVQ-8D-4096 quant");
            assert_eq!(dev_codes_8d.len(), host_codes_8d.len());
            assert_eq!(dev_scales_8d.len(), host_scales_8d.len());
            let deq_4096 = |q: &[u8], s: &[u8]| -> Vec<f32> {
                let s_f16: Vec<f16> = s
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| f16::from_bits(u16::from_le_bytes(*c)))
                    .collect();
                let mut out = Vec::with_capacity(n_rows * in_dim);
                for r in 0..n_rows {
                    out.extend_from_slice(&dequant_row_absvq4096(
                        &q[r * n_chunks * 80..(r + 1) * n_chunks * 80],
                        &s_f16[r * row_scales..(r + 1) * row_scales],
                        ABSVQ_4096_CB,
                        group_shift,
                    ));
                }
                out
            };
            let host_sqnr_8d = compute_sqnr(&deq_4096(&host_codes_8d, &host_scales_8d));
            let dev_sqnr_8d = compute_sqnr(&deq_4096(&dev_codes_8d, &dev_scales_8d));
            eprintln!(
                "[gpu_absvq_packer] 8D-4096 (g{}): cpu_sqnr={host_sqnr_8d:.2} dB, gpu_sqnr={dev_sqnr_8d:.2} dB",
                1usize << group_shift
            );
            assert!(
                dev_sqnr_8d > 13.0,
                "GPU AbsVQ-8D-4096 SQNR {dev_sqnr_8d:.2} dB <= 13.0 dB"
            );
            assert!(
                (dev_sqnr_8d - host_sqnr_8d).abs() < 0.25,
                "GPU vs CPU AbsVQ-8D-4096 SQNR mismatch: gpu={dev_sqnr_8d:.2} cpu={host_sqnr_8d:.2}"
            );

            // 3. AbsVQ-8D-256 (64 B/chunk: 32 x [idx: u8, sgn: u8])
            let (host_codes_8d256, host_scales_8d256) = quantize_nvfp4_slab_to_absvq8d256(
                &nvfp4_q,
                &nvfp4_s,
                &gs2,
                n_rows,
                in_dim,
                group_shift,
            );
            let (dev_codes_8d256, dev_scales_8d256) = packer
                .quantize_slab(
                    MoeMatrixFormat::AbsVq8d256,
                    &nvfp4_q,
                    &nvfp4_s,
                    &gs2,
                    n_experts,
                    out_dim,
                    in_dim,
                    group_shift,
                )
                .expect("GPU AbsVQ-8D-256 quant");
            assert_eq!(dev_codes_8d256.len(), n_rows * n_chunks * 64);
            assert_eq!(dev_codes_8d256.len(), host_codes_8d256.len());
            assert_eq!(dev_scales_8d256.len(), host_scales_8d256.len());
            let deq_8d256 = |q: &[u8], s: &[u8]| -> Vec<f32> {
                let s_f16: Vec<f16> = s
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| f16::from_bits(u16::from_le_bytes(*c)))
                    .collect();
                let q_u16: Vec<u16> = q
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| u16::from_le_bytes(*c))
                    .collect();
                let row_u16 = n_chunks * 32;
                let mut out = Vec::with_capacity(n_rows * in_dim);
                for r in 0..n_rows {
                    out.extend_from_slice(&dequant_row_absvq256(
                        &q_u16[r * row_u16..(r + 1) * row_u16],
                        &s_f16[r * row_scales..(r + 1) * row_scales],
                        ABSVQ_8D256_CB,
                        group_shift,
                    ));
                }
                out
            };
            let host_sqnr_8d256 = compute_sqnr(&deq_8d256(&host_codes_8d256, &host_scales_8d256));
            let dev_sqnr_8d256 = compute_sqnr(&deq_8d256(&dev_codes_8d256, &dev_scales_8d256));
            eprintln!(
                "[gpu_absvq_packer] 8D-256 (g{}): cpu_sqnr={host_sqnr_8d256:.2} dB, gpu_sqnr={dev_sqnr_8d256:.2} dB",
                1usize << group_shift
            );
            assert!(
                dev_sqnr_8d256 > 9.5,
                "GPU AbsVQ-8D-256 SQNR {dev_sqnr_8d256:.2} dB <= 9.5 dB"
            );
            assert!(
                (dev_sqnr_8d256 - host_sqnr_8d256).abs() < 0.25,
                "GPU vs CPU AbsVQ-8D-256 SQNR mismatch: gpu={dev_sqnr_8d256:.2} cpu={host_sqnr_8d256:.2}"
            );

            // 4. AbsVQ-8D-16 (48 B/chunk: 16 B nibbles + 32 B signs)
            let (host_codes_8d16, host_scales_8d16) = quantize_nvfp4_slab_to_absvq8d16(
                &nvfp4_q,
                &nvfp4_s,
                &gs2,
                n_rows,
                in_dim,
                group_shift,
            );
            let (dev_codes_8d16, dev_scales_8d16) = packer
                .quantize_slab(
                    MoeMatrixFormat::AbsVq8d16,
                    &nvfp4_q,
                    &nvfp4_s,
                    &gs2,
                    n_experts,
                    out_dim,
                    in_dim,
                    group_shift,
                )
                .expect("GPU AbsVQ-8D-16 quant");
            assert_eq!(dev_codes_8d16.len(), n_rows * n_chunks * 48);
            assert_eq!(dev_codes_8d16.len(), host_codes_8d16.len());
            assert_eq!(dev_scales_8d16.len(), host_scales_8d16.len());
            let unpack_8d16 = |q: &[u8], s: &[u8]| -> Vec<f32> {
                let s_f16: Vec<f16> = s
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| f16::from_bits(u16::from_le_bytes(*c)))
                    .collect();
                let mut out = Vec::with_capacity(n_rows * in_dim);
                for r in 0..n_rows {
                    out.extend_from_slice(&dequant_row_absvq8d16(
                        &q[r * n_chunks * 48..(r + 1) * n_chunks * 48],
                        &s_f16[r * row_scales..(r + 1) * row_scales],
                        ABSVQ_8D16_CB,
                        group_shift,
                    ));
                }
                out
            };
            let host_sqnr_8d16 = compute_sqnr(&unpack_8d16(&host_codes_8d16, &host_scales_8d16));
            let dev_sqnr_8d16 = compute_sqnr(&unpack_8d16(&dev_codes_8d16, &dev_scales_8d16));
            eprintln!(
                "[gpu_absvq_packer] 8D-16  (g{}): cpu_sqnr={host_sqnr_8d16:.2} dB, gpu_sqnr={dev_sqnr_8d16:.2} dB",
                1usize << group_shift
            );
            assert!(
                dev_sqnr_8d16 > 6.5,
                "GPU AbsVQ-8D-16 SQNR {dev_sqnr_8d16:.2} dB <= 6.5 dB"
            );
            assert!(
                (dev_sqnr_8d16 - host_sqnr_8d16).abs() < 0.15,
                "GPU vs CPU AbsVQ-8D-16 SQNR mismatch: gpu={dev_sqnr_8d16:.2} cpu={host_sqnr_8d16:.2}"
            );
        }
    }

    fn make_gaussian_bf16_bytes(rng: &mut u64, n: usize, std_dev: f32) -> Vec<u8> {
        use crate::host_sampling::splitmix64_f32;
        use half::bf16;

        let mut out = Vec::with_capacity(n * 2);
        for _ in 0..n {
            let mut sum = 0.0_f32;
            for _ in 0..12 {
                sum += splitmix64_f32(rng);
            }
            let val = (sum - 6.0_f32) * std_dev;
            out.extend_from_slice(&bf16::from_f32(val).to_bits().to_le_bytes());
        }
        out
    }

    #[expect(
        clippy::too_many_lines,
        reason = "synthesizes a complete DFly-2 checkpoint fixture with large BF16 dense linears, small norms/gates, and MXFP4 experts"
    )]
    fn create_synthetic_dfly2_dir(dir: &Path) {
        let mut rng = 0xdf12_2026_cafe_babe_u64;

        // Large 2D BF16 linear weights (>= 1_048_576 elements, cols % 32 == 0) matching real
        // DFly-2 tensor names (`eh_proj`, `wq_b`, `wo_a`, `wo_b`, `hidden_correction.*`).
        let eh_proj = make_gaussian_bf16_bytes(&mut rng, 1024 * 1024, 0.04);
        let q_up_proj = make_gaussian_bf16_bytes(&mut rng, 1024 * 1024, 0.03);
        let attn_out_first = make_gaussian_bf16_bytes(&mut rng, 1024 * 1024, 0.05);
        let attn_out_second = make_gaussian_bf16_bytes(&mut rng, 1024 * 1024, 0.025);
        let up_proj = make_gaussian_bf16_bytes(&mut rng, 1024 * 1024, 0.035);
        let gate_proj = make_gaussian_bf16_bytes(&mut rng, 1024 * 1024, 0.035);

        // Small BF16 / F32 tensors (< 1_048_576 elements) that must be copied verbatim.
        let norm_w = make_gaussian_bf16_bytes(&mut rng, 1024, 0.1);
        let q_down_proj = make_gaussian_bf16_bytes(&mut rng, 256 * 1024, 0.04); // 262,144 < 1,048,576
        let router_gate = make_gaussian_bf16_bytes(&mut rng, 128 * 1024, 0.05);
        let gate_bias: Vec<u8> = (0..128u32)
            .flat_map(|i| ((i as f32) * 0.01).to_le_bytes())
            .collect();

        // MXFP4 routed experts (`2` experts, `out_dim = 256`, `in_dim = 512`, `packed_k = 256`).
        let exp_out = 256usize;
        let exp_in = 512usize;
        let mut tensors: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = vec![
            (
                "model.mtp_fusion.enorm.weight".to_owned(),
                "BF16",
                vec![1024],
                norm_w.clone(),
            ),
            (
                "model.mtp_fusion.eh_proj.weight".to_owned(),
                "BF16",
                vec![1024, 1024],
                eh_proj,
            ),
            (
                "model.layers.0.attn_norm.weight".to_owned(),
                "BF16",
                vec![1024],
                norm_w.clone(),
            ),
            (
                "model.layers.0.attn.wq_a.weight".to_owned(),
                "BF16",
                vec![256, 1024],
                q_down_proj,
            ),
            (
                "model.layers.0.attn.wq_b.weight".to_owned(),
                "BF16",
                vec![1024, 1024],
                q_up_proj,
            ),
            (
                "model.layers.0.attn.wo_a.weight".to_owned(),
                "BF16",
                vec![1024, 1024],
                attn_out_first,
            ),
            (
                "model.layers.0.attn.wo_b.weight".to_owned(),
                "BF16",
                vec![1024, 1024],
                attn_out_second,
            ),
            (
                "model.layers.0.ffn.gate.weight".to_owned(),
                "BF16",
                vec![128, 1024],
                router_gate,
            ),
            (
                "model.layers.0.ffn.gate.bias".to_owned(),
                "F32",
                vec![128],
                gate_bias,
            ),
            (
                "model.hidden_correction.up_proj.weight".to_owned(),
                "BF16",
                vec![1024, 1024],
                up_proj,
            ),
            (
                "model.hidden_correction.gate_proj.weight".to_owned(),
                "BF16",
                vec![1024, 1024],
                gate_proj,
            ),
            (
                "model.final_norm.weight".to_owned(),
                "BF16",
                vec![1024],
                norm_w,
            ),
        ];

        for e in 0..2usize {
            for (proj, rows, cols) in [
                ("w1", exp_out, exp_in),
                ("w3", exp_out, exp_in),
                ("w2", exp_in, exp_out * 2),
            ] {
                let q_val = ((e * 19 + rows + 7) & 0x77) as u8;
                tensors.push((
                    format!("model.layers.0.ffn.experts.{e}.{proj}.weight"),
                    "U8",
                    vec![rows, cols / 2],
                    vec![q_val; rows * (cols / 2)],
                ));
                tensors.push((
                    format!("model.layers.0.ffn.experts.{e}.{proj}.scale"),
                    "F8_E8M0",
                    vec![rows, cols / 32],
                    vec![125u8; rows * (cols / 32)],
                ));
            }
        }

        let refs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = tensors
            .iter()
            .map(|(n, d, s, b)| (n.as_str(), *d, s.clone(), b.clone()))
            .collect();
        write_test_shard(&dir.join("model.safetensors"), &refs);
        fs::write(
            dir.join("config.json"),
            r#"{"model_type":"dfly2","dfly_config":{"block_size":6,"target_kv_layers":[28],"target_index_layers":[28]},"text_config":{"hidden_size":1024}}"#,
        )
        .unwrap();
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies dense FP8-B32 UE8M0 roundtrip, >28 dB SQNR, ~2x size reduction, native SafetensorsShardIndex::load_linear parity, and optional AbsVq4d256 expert packing"
    )]
    fn pack_dfly2_dir_dense_fp8_b32_and_optional_absvq_roundtrip() {
        use crate::dsv41::weights::{Dsv41LinearWeight, SafetensorsShardIndex};

        let src_tmp = tempfile::tempdir().unwrap();
        create_synthetic_dfly2_dir(src_tmp.path());

        // 1. Dense FP8-B32 UE8M0 only (`quantize_experts_absvq = false`).
        let dst_fp8 = tempfile::tempdir().unwrap();
        let sum = pack_dfly2_dir(src_tmp.path(), dst_fp8.path(), false).unwrap();

        assert_eq!(sum.num_quantized_dense, 6);
        assert_eq!(sum.num_absvq_expert_slabs, 0);
        let dense_ratio = (sum.dense_bf16_bytes_before as f64) / (sum.dense_fp8_bytes_after as f64);
        eprintln!(
            "[pack_dfly2_dir dense FP8-B32] before={} B, after={} B ({dense_ratio:.3}x), \
             mean_sqnr={:.2} dB, min_sqnr={:.2} dB",
            sum.dense_bf16_bytes_before,
            sum.dense_fp8_bytes_after,
            sum.mean_dense_sqnr_db,
            sum.min_dense_sqnr_db
        );
        assert!(
            dense_ratio > 1.95 && dense_ratio <= 2.01,
            "expected ~2.0x dense byte reduction, got {dense_ratio:.4}x"
        );
        assert!(
            sum.min_dense_sqnr_db > 28.0,
            "expected DFly-2 FP8-B32 min SQNR > 28 dB, got {:.2} dB",
            sum.min_dense_sqnr_db
        );
        assert!(
            sum.mean_dense_sqnr_db > 30.0,
            "expected DFly-2 FP8-B32 mean SQNR > 30 dB, got {:.2} dB",
            sum.mean_dense_sqnr_db
        );

        // Verify metadata files & manifest round-trip.
        assert!(dst_fp8.path().join("config.json").is_file());
        assert!(
            dst_fp8
                .path()
                .join("model.safetensors.index.json")
                .is_file()
        );
        let manifest = Dfly2QuantManifest::load(dst_fp8.path()).unwrap();
        assert_eq!(manifest.format, DFLY2_MANIFEST_FORMAT);
        assert_eq!(manifest.dense_format, "fp8_e4m3_b32_ue8m0");
        assert_eq!(manifest.dense_scale_suffix, "scale");
        assert_eq!(manifest.dense_block_size, [32, 32]);
        assert_eq!(manifest.experts_format, "mxfp4");
        assert!(!manifest.contiguous_moe_slabs);
        assert_eq!(manifest.num_quantized_dense, 6);

        // Verify exact tensor shapes & dtypes in packed index.
        let dst_idx = StreamingSourceIndex::open(dst_fp8.path()).unwrap();
        for prefix in [
            "model.mtp_fusion.eh_proj",
            "model.layers.0.attn.wq_b",
            "model.layers.0.attn.wo_a",
            "model.layers.0.attn.wo_b",
            "model.hidden_correction.up_proj",
            "model.hidden_correction.gate_proj",
        ] {
            let w = &dst_idx.tensors[&format!("{prefix}.weight")];
            let s = &dst_idx.tensors[&format!("{prefix}.scale")];
            assert_eq!(w.dtype, "F8_E4M3");
            assert_eq!(w.shape, vec![1024, 1024]);
            assert_eq!(s.dtype, "F8_E8M0");
            assert_eq!(s.shape, vec![32, 32]);
        }
        // Small BF16 linears, norms, biases, and MXFP4 experts remain verbatim.
        assert_eq!(
            dst_idx.tensors["model.layers.0.attn.wq_a.weight"].dtype,
            "BF16"
        );
        assert!(
            !dst_idx
                .tensors
                .contains_key("model.layers.0.attn.wq_a.scale")
        );
        assert_eq!(
            dst_idx.tensors["model.layers.0.ffn.gate.weight"].dtype,
            "BF16"
        );
        assert_eq!(dst_idx.tensors["model.layers.0.ffn.gate.bias"].dtype, "F32");
        assert_eq!(
            dst_idx.tensors["model.layers.0.ffn.experts.0.w1.weight"].dtype,
            "U8"
        );
        assert_eq!(
            dst_idx.tensors["model.layers.0.ffn.experts.0.w1.scale"].dtype,
            "F8_E8M0"
        );

        // Verify native `SafetensorsShardIndex::load_linear` loads FP8-B32 UE8M0 directly and
        // matches BF16 `matvec` with > 30 dB SQNR!
        let mut src_reader = SafetensorsShardIndex::open(src_tmp.path()).unwrap();
        let mut dst_reader = SafetensorsShardIndex::open(dst_fp8.path()).unwrap();
        let orig_lin = src_reader.load_linear("model.mtp_fusion.eh_proj").unwrap();
        let quant_lin = dst_reader.load_linear("model.mtp_fusion.eh_proj").unwrap();
        assert!(matches!(quant_lin, Dsv41LinearWeight::Fp8B32Ue8m0 { .. }));
        let x: Vec<f32> = (0..1024).map(|i| ((i % 29) as f32 - 14.0) * 0.05).collect();
        let y_ref = orig_lin.matvec_vec(&x);
        let y_q = quant_lin.matvec_vec(&x);
        let mut sig = 0.0_f64;
        let mut err = 0.0_f64;
        for (&a, &b) in y_ref.iter().zip(&y_q) {
            let af = f64::from(a);
            let df = af - f64::from(b);
            sig += af * af;
            err += df * df;
        }
        let matvec_sqnr = 10.0 * (sig / err.max(1e-24)).log10();
        eprintln!("[pack_dfly2_dir matvec parity] eh_proj matvec SQNR={matvec_sqnr:.2} dB");
        assert!(
            matvec_sqnr > 30.0,
            "expected native Fp8B32Ue8m0 matvec SQNR > 30 dB, got {matvec_sqnr:.2} dB"
        );

        // 2. Dense FP8-B32 + optional `AbsVq4d256` experts (`quantize_experts_absvq = true`).
        let dst_absvq = tempfile::tempdir().unwrap();
        let sum_absvq = pack_dfly2_dir(src_tmp.path(), dst_absvq.path(), true).unwrap();
        assert_eq!(sum_absvq.num_quantized_dense, 6);
        assert_eq!(sum_absvq.num_absvq_expert_slabs, 3);
        let absvq_manifest = Dfly2QuantManifest::load(dst_absvq.path()).unwrap();
        assert_eq!(absvq_manifest.experts_format, "absvq4d256");
        assert_eq!(absvq_manifest.absvq_group_shift, Some(8));
        assert!(absvq_manifest.contiguous_moe_slabs);
        let exp_shrink = 1.0
            - (absvq_manifest.expert_bytes_after as f64)
                / (absvq_manifest.expert_bytes_before as f64);
        eprintln!(
            "[pack_dfly2_dir AbsVQ experts] before={} B, after={} B ({:.1}% smaller)",
            absvq_manifest.expert_bytes_before,
            absvq_manifest.expert_bytes_after,
            exp_shrink * 100.0
        );
        assert!(
            exp_shrink > 0.24,
            "expected AbsVq4d256 experts > 24% smaller than MXFP4, got {:.1}%",
            exp_shrink * 100.0
        );
        let absvq_idx = StreamingSourceIndex::open(dst_absvq.path()).unwrap();
        assert_eq!(
            absvq_idx.tensors["model.layers.0.ffn.experts.w1.weight"].shape,
            vec![2, 256, 192]
        );
        assert_eq!(
            absvq_idx.tensors["model.layers.0.ffn.experts.w1.scale"].shape,
            vec![2, 256, 2]
        );
        assert_eq!(
            absvq_idx.tensors["model.layers.0.ffn.experts.w1.scale"].dtype,
            "F16"
        );
    }

    #[test]
    fn quantize_bf16_to_fp8_b32_ue8m0_handles_non_multiple_rows_and_zero_tiles() {
        let mut rng = 0x1234_5678_9abc_def0_u64;
        let rows = 50usize; // not a multiple of 32 -> ceil(50/32) = 2 scale rows
        let cols = 64usize; // 2 scale cols
        let mut bf16 = make_gaussian_bf16_bytes(&mut rng, rows * cols, 0.2);
        // Zero out the entire bottom-right tile (rows 32..50, cols 32..64).
        for r in 32..rows {
            for c in 32..cols {
                let off = (r * cols + c) * 2;
                bf16[off] = 0;
                bf16[off + 1] = 0;
            }
        }
        let (q, s, sqnr_db) = quantize_bf16_to_fp8_b32_ue8m0(&bf16, rows, cols).unwrap();
        assert_eq!(q.len(), rows * cols);
        assert_eq!(s.len(), 2 * 2);
        assert!(sqnr_db > 30.0, "expected SQNR > 30 dB, got {sqnr_db:.2} dB");

        let recon = dequantize_fp8_b32_ue8m0_to_f32(&q, &s, rows, cols).unwrap();
        assert!(recon.iter().all(|v| v.is_finite()));
        for r in 32..rows {
            for c in 32..cols {
                assert_eq!(recon[r * cols + c].to_bits(), 0.0_f32.to_bits());
            }
        }
    }

    #[test]
    fn heavy_and_dense_nvfp4_recipes_parse_and_layer_formats() {
        assert_eq!(
            Dsv41PackRecipe::parse("spark-2x-heavy-2.6bpw").unwrap(),
            Dsv41PackRecipe::Spark2xHeavy26Bpw
        );
        assert_eq!(
            Dsv41PackRecipe::parse("spark-2x-dense-nvfp4").unwrap(),
            Dsv41PackRecipe::Spark2xDenseNvfp4
        );
        assert_eq!(
            Dsv41PackRecipe::parse("spark-2x-2.4bpw-asym").unwrap(),
            Dsv41PackRecipe::Spark2x24BpwAsym
        );
        assert_eq!(
            Dsv41PackRecipe::parse("spark-1x-2bpw").unwrap(),
            Dsv41PackRecipe::Spark1x2Bpw
        );
        assert_eq!(
            Dsv41PackRecipe::parse("spark-1x-extreme").unwrap(),
            Dsv41PackRecipe::Spark1xExtreme
        );

        assert!(!Dsv41PackRecipe::Spark2xHeavy26Bpw.quantizes_dense_nvfp4());
        assert!(!Dsv41PackRecipe::Spark2x24BpwAsym.quantizes_dense_nvfp4());
        assert!(Dsv41PackRecipe::Spark2xDenseNvfp4.quantizes_dense_nvfp4());
        assert!(Dsv41PackRecipe::Spark1x2Bpw.quantizes_dense_nvfp4());
        assert!(Dsv41PackRecipe::Spark1xExtreme.quantizes_dense_nvfp4());

        assert_eq!(
            Dsv41PackRecipe::Spark2x24BpwAsym.layer_formats_for_layer(0, 40),
            (
                MoeMatrixFormat::AbsVq8d256,
                MoeMatrixFormat::AbsVq8d256,
                MoeMatrixFormat::AbsVq4d256
            )
        );
        assert_eq!(
            Dsv41PackRecipe::Spark2x24BpwAsym.layer_formats_for_layer(39, 40),
            (
                MoeMatrixFormat::AbsVq8d256,
                MoeMatrixFormat::AbsVq8d256,
                MoeMatrixFormat::AbsVq4d256
            )
        );

        // spark-2x-heavy-2.6bpw: w1/w3=AbsVq4096 everywhere, w2=AbsVq4d256 (0..20) & Nvfp4 (20..40)
        assert_eq!(
            Dsv41PackRecipe::Spark2xHeavy26Bpw.layer_formats_for_layer(0, 40),
            (
                MoeMatrixFormat::AbsVq4096,
                MoeMatrixFormat::AbsVq4096,
                MoeMatrixFormat::AbsVq4d256
            )
        );
        assert_eq!(
            Dsv41PackRecipe::Spark2xHeavy26Bpw.layer_formats_for_layer(20, 40),
            (
                MoeMatrixFormat::AbsVq4096,
                MoeMatrixFormat::AbsVq4096,
                MoeMatrixFormat::Nvfp4
            )
        );
        assert_eq!(
            Dsv41PackRecipe::Spark1x2Bpw.layer_formats_for_layer(0, 40),
            (
                MoeMatrixFormat::AbsVq8d256,
                MoeMatrixFormat::AbsVq8d256,
                MoeMatrixFormat::AbsVq8d256
            )
        );
        assert_eq!(
            Dsv41PackRecipe::Spark1xExtreme.layer_formats_for_layer(0, 40),
            (
                MoeMatrixFormat::AbsVq8d16,
                MoeMatrixFormat::AbsVq8d16,
                MoeMatrixFormat::AbsVq8d256
            )
        );
    }

    #[test]
    fn pack_dsv41_delta_w2_upgrade_writes_only_changed_shards_and_loads_nvfp4() {
        use crate::dsv41::weights::{Dsv41ExpertWeight, SafetensorsShardIndex};

        let src_tmp = tempfile::tempdir().unwrap();
        create_synthetic_dsv41_checkpoint(src_tmp.path());

        // Step 1: Pack Stage 1 [2..4) with `spark-2x-3bpw` (all w1/w3/w2 = AbsVq4d256).
        let base_tmp = tempfile::tempdir().unwrap();
        let base_sum = pack_dsv41_checkpoint(
            src_tmp.path(),
            base_tmp.path(),
            &Dsv41PackOptions::for_stage(Dsv41PackRecipe::Spark2x3Bpw, 2, 4),
        )
        .unwrap();
        assert_eq!(base_sum.num_reused_shards, 0);

        // Step 2: Delta-only upgrade Stage 1 [2..4) -> `spark-2x-backheavy`
        // (on layers 2..4, w1/w3 stay AbsVq4d256 and ONLY w2 changes to native NVFP4!).
        let delta_tmp = tempfile::tempdir().unwrap();
        let delta_opts = Dsv41PackOptions::for_stage(Dsv41PackRecipe::Spark2xBackHeavy, 2, 4)
            .with_delta_from(base_tmp.path());
        let delta_sum =
            pack_dsv41_checkpoint(src_tmp.path(), delta_tmp.path(), &delta_opts).unwrap();

        assert_eq!(delta_sum.recipe, Dsv41PackRecipe::Spark2xBackHeavy);
        assert_eq!(delta_sum.stage, Some((2, 4)));
        // Exactly 2 new delta shards (L2.w2 and L3.w2) written; all base shards reused!
        assert_eq!(delta_sum.num_shards, 2);
        assert!(delta_sum.num_reused_shards >= 3);
        assert!(
            delta_sum.total_written_bytes < base_sum.total_written_bytes,
            "delta written bytes ({}) should be strictly less than full stage ({})",
            delta_sum.total_written_bytes,
            base_sum.total_written_bytes
        );

        // Verify the exact delta shard files exist and no w1/w3 delta shards were written.
        assert!(
            delta_tmp
                .path()
                .join("siphon-delta-w2-layer-02.safetensors")
                .is_file()
        );
        assert!(
            delta_tmp
                .path()
                .join("siphon-delta-w2-layer-03.safetensors")
                .is_file()
        );
        assert!(
            !delta_tmp
                .path()
                .join("siphon-delta-w1-layer-02.safetensors")
                .exists()
        );

        // Verify merged manifest & index JSON.
        let m = Dsv41QuantManifest::load(delta_tmp.path()).unwrap();
        assert_eq!(m.recipe, Dsv41PackRecipe::Spark2xBackHeavy);
        for l in 2..4 {
            assert_eq!(m.layers[&l].w1, MoeMatrixFormat::AbsVq4d256);
            assert_eq!(m.layers[&l].w3, MoeMatrixFormat::AbsVq4d256);
            assert_eq!(m.layers[&l].w2, MoeMatrixFormat::Nvfp4);
        }

        let idx_text =
            fs::read_to_string(delta_tmp.path().join("model.safetensors.index.json")).unwrap();
        let idx_val: Value = serde_json::from_str(&idx_text).unwrap();
        let wm = idx_val["weight_map"].as_object().unwrap();
        assert_eq!(
            wm["layers.2.ffn.experts.w2.weight"].as_str(),
            Some("siphon-delta-w2-layer-02.safetensors")
        );
        assert_eq!(
            wm["layers.3.ffn.experts.w2.weight_scale_2"].as_str(),
            Some("siphon-delta-w2-layer-03.safetensors")
        );
        assert!(!wm.contains_key("layers.2.ffn.experts.w2.scale"));
        assert!(
            wm["layers.2.ffn.experts.w1.weight"]
                .as_str()
                .unwrap()
                .starts_with("model-")
        );

        // Verify native `SafetensorsShardIndex::open` resolves upgraded NVFP4 `w2` (not old AbsVQ)!
        let mut reader = SafetensorsShardIndex::open(delta_tmp.path()).unwrap();
        let w2_l2 = reader
            .load_packed_slab_experts(
                "layers.2.ffn",
                "w2",
                m.layers[&2].w2,
                m.layers[&2].group_shift,
                256,
                256,
                2,
            )
            .unwrap();
        match w2_l2 {
            Dsv41ExpertWeight::Nvfp4 {
                weight,
                weight_scale,
                weight_scale_2,
                num_experts,
                out_dim,
                in_dim,
            } => {
                assert_eq!((num_experts, out_dim, in_dim), (2, 256, 256));
                assert_eq!(weight.len(), 2 * 256 * 128);
                assert_eq!(weight_scale.len(), 2 * 256 * 16);
                assert!((weight_scale_2[0] - 0.5).abs() < 1e-6);
                assert!((weight_scale_2[1] - 0.75).abs() < 1e-6);
            }
            other => panic!("expected Nvfp4 for delta-upgraded L2.w2, got {other:?}"),
        }
    }

    /// Extends `create_synthetic_dsv41_checkpoint` with routed experts on `mtp.0` (in either
    /// ModelOpt NVFP4 or MXFP4 format) so both full `--mtp-t16` packing and fast
    /// `--repack-mtp-only` repacking can be verified end-to-end.
    fn create_synthetic_dsv41_checkpoint_with_mtp_experts(dir: &Path, mtp_use_mxfp4: bool) {
        create_synthetic_dsv41_checkpoint(dir);
        let hidden = 256usize;
        let moe_inter = 256usize;
        let n_experts = 2usize;

        let index_path = dir.join("model.safetensors.index.json");
        let mut idx_val: Value =
            serde_json::from_str(&fs::read_to_string(&index_path).unwrap()).unwrap();
        let wm = idx_val["weight_map"].as_object_mut().unwrap();

        let mut mtp_ts: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = vec![
            (
                "mtp.0.attn_norm.weight".to_owned(),
                "BF16",
                vec![hidden],
                vec![0x80u8; hidden * 2],
            ),
            (
                "mtp.0.main_proj.weight".to_owned(),
                "F8_E4M3",
                vec![hidden, hidden],
                vec![0x38u8; hidden * hidden],
            ),
        ];
        for e in 0..n_experts {
            for (proj, rows, cols) in [
                ("w1", moe_inter, hidden),
                ("w3", moe_inter, hidden),
                ("w2", hidden, moe_inter),
            ] {
                let q_val = ((e * 11 + 5) & 0x77) as u8;
                mtp_ts.push((
                    format!("mtp.0.ffn.experts.{e}.{proj}.weight"),
                    "U8",
                    vec![rows, cols / 2],
                    vec![q_val; rows * (cols / 2)],
                ));
                if mtp_use_mxfp4 {
                    mtp_ts.push((
                        format!("mtp.0.ffn.experts.{e}.{proj}.scale"),
                        "F8_E8M0",
                        vec![rows, cols / 32],
                        vec![127u8; rows * (cols / 32)],
                    ));
                } else {
                    mtp_ts.push((
                        format!("mtp.0.ffn.experts.{e}.{proj}.weight_scale"),
                        "F8_E4M3",
                        vec![rows, cols / 16],
                        vec![0x38u8; rows * (cols / 16)],
                    ));
                    let gs2 = 0.5f32 + 0.25 * (e as f32);
                    mtp_ts.push((
                        format!("mtp.0.ffn.experts.{e}.{proj}.weight_scale_2"),
                        "F32",
                        vec![],
                        gs2.to_le_bytes().to_vec(),
                    ));
                }
            }
        }
        let mtp_fname = "model-00008-of-00009.safetensors";
        let refs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = mtp_ts
            .iter()
            .map(|(n, d, s, b)| (n.as_str(), *d, s.clone(), b.clone()))
            .collect();
        write_test_shard(&dir.join(mtp_fname), &refs);
        for (name, _, _, _) in &mtp_ts {
            wm.insert(name.clone(), Value::String(mtp_fname.to_owned()));
        }
        fs::write(&index_path, serde_json::to_string_pretty(&idx_val).unwrap()).unwrap();
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies full --mtp-t16 pack and fast --repack-mtp-only for both NVFP4 and MXFP4 MTP sources plus MoE family detection"
    )]
    fn pack_dsv41_mtp_t16_full_and_repack_only_nvfp4_and_mxfp4() {
        use crate::dsv41::Dsv41ExpertWeight;
        use crate::dsv41::weights::SafetensorsShardIndex;

        for mtp_use_mxfp4 in [false, true] {
            let src_tmp = tempfile::tempdir().unwrap();
            create_synthetic_dsv41_checkpoint_with_mtp_experts(src_tmp.path(), mtp_use_mxfp4);

            // 1. Full pack with backbone NVFP4 + MTP T16 K=4 (verifies detect_dsv41_moe_families
            //    detects T16 solely from `mtp_layers` even when backbone has no T16!).
            let full_tmp = tempfile::tempdir().unwrap();
            let full_opts = Dsv41PackOptions::full(Dsv41PackRecipe::Nvfp4).with_mtp_t16_k(4);
            let full_sum = pack_dsv41_checkpoint(src_tmp.path(), full_tmp.path(), &full_opts)
                .expect("full pack with mtp-t16");
            assert_eq!(full_sum.num_reused_shards, 0);

            let full_m = Dsv41QuantManifest::load(full_tmp.path()).unwrap();
            assert_eq!(full_m.t16_state_bits, Some(10));
            assert_eq!(full_m.t16_mul.as_deref(), Some("0x9597"));
            assert_eq!(full_m.mtp_layers.len(), 1);
            assert_eq!(full_m.mtp_layers[&0].w1, MoeMatrixFormat::T16K4);
            assert_eq!(full_m.mtp_layers[&0].w3, MoeMatrixFormat::T16K4);
            assert_eq!(full_m.mtp_layers[&0].w2, MoeMatrixFormat::T16K4);
            assert_eq!(full_m.mtp_layers[&0].group_shift, 8);

            let mut full_reader = SafetensorsShardIndex::open(full_tmp.path()).unwrap();
            assert!(full_reader.contains("mtp.0.attn_norm.weight"));
            assert!(full_reader.contains("mtp.0.main_proj.weight"));
            assert!(full_reader.contains("mtp.0.ffn.experts.w1.weight"));
            assert!(full_reader.contains("mtp.0.ffn.experts.w1.scale"));
            assert!(!full_reader.contains("mtp.0.ffn.experts.0.w1.weight"));
            assert_eq!(
                full_reader
                    .tensor_loc("mtp.0.ffn.experts.w1.weight")
                    .unwrap()
                    .shape,
                vec![2, 256, 64]
            );
            assert_eq!(
                full_reader
                    .tensor_loc("mtp.0.ffn.experts.w1.scale")
                    .unwrap()
                    .shape,
                vec![2, 256, 1]
            );

            let mut det_cfg = Dsv41Config::synthetic_small();
            det_cfg.num_hidden_layers = 4;
            det_cfg.num_nextn_predict_layers = 1;
            det_cfg.dspark_block_size = 4;
            let (has_bf16, has_absvq, has_mxfp4, has_nvfp4_pe) =
                full_reader.detect_dsv41_moe_families(0, 4, &det_cfg, Some(&full_m));
            assert!(!has_bf16);
            assert!(
                has_absvq,
                "detect_dsv41_moe_families must detect T16 in mtp_layers"
            );
            assert!(!has_mxfp4);
            assert!(has_nvfp4_pe);

            let mtp_w1 = full_reader
                .load_packed_slab_experts("mtp.0.ffn", "w1", MoeMatrixFormat::T16K4, 8, 256, 256, 2)
                .unwrap();
            assert!(matches!(mtp_w1, Dsv41ExpertWeight::T16K4 { .. }));

            // 2. Two-step fast repack: first pack backbone to T16 K=4 WITHOUT --mtp-t16, then
            //    run fast `--repack-mtp-only --mtp-t16 3` into a new directory.
            let base_tmp = tempfile::tempdir().unwrap();
            let _ = pack_dsv41_checkpoint(
                src_tmp.path(),
                base_tmp.path(),
                &Dsv41PackOptions::full(Dsv41PackRecipe::T16206Bpw),
            )
            .expect("base pack without mtp-t16");
            let base_idx: Value = serde_json::from_str(
                &fs::read_to_string(base_tmp.path().join("model.safetensors.index.json")).unwrap(),
            )
            .unwrap();
            let base_total_size = base_idx["metadata"]["total_size"].as_u64().unwrap();
            let old_mtp_shard = base_idx["weight_map"]["mtp.0.main_proj.weight"]
                .as_str()
                .unwrap()
                .to_owned();

            let repack_tmp = tempfile::tempdir().unwrap();
            let repack_opts = Dsv41PackOptions::full(Dsv41PackRecipe::T16206Bpw)
                .with_mtp_t16_k(3)
                .with_repack_mtp_only(true);
            let repack_sum =
                pack_dsv41_checkpoint(base_tmp.path(), repack_tmp.path(), &repack_opts)
                    .expect("fast repack-mtp-only");
            assert_eq!(repack_sum.num_shards, 1);
            assert!(repack_sum.num_reused_shards >= 6);
            assert!(
                repack_tmp
                    .path()
                    .join("siphon-mtp-00.safetensors")
                    .is_file()
            );
            assert!(
                !repack_tmp.path().join(&old_mtp_shard).exists(),
                "old raw MTP shard `{old_mtp_shard}` must NOT be hardlinked into repack dst"
            );

            let repack_m = Dsv41QuantManifest::load(repack_tmp.path()).unwrap();
            assert_eq!(repack_m.layers.len(), 4);
            assert_eq!(repack_m.mtp_layers.len(), 1);
            assert_eq!(repack_m.mtp_layers[&0].w1, MoeMatrixFormat::T16K3);
            assert_eq!(repack_m.mtp_layers[&0].w3, MoeMatrixFormat::T16K3);
            assert_eq!(repack_m.mtp_layers[&0].w2, MoeMatrixFormat::T16K3);
            assert_eq!(repack_m.mtp_layers[&0].group_shift, 8);

            let repack_idx: Value = serde_json::from_str(
                &fs::read_to_string(repack_tmp.path().join("model.safetensors.index.json"))
                    .unwrap(),
            )
            .unwrap();
            let repack_total_size = repack_idx["metadata"]["total_size"].as_u64().unwrap();
            assert!(
                repack_total_size < base_total_size,
                "repacked T16-K3 MTP checkpoint ({repack_total_size}) must be smaller than raw MTP ({base_total_size})"
            );
            let mut repack_reader = SafetensorsShardIndex::open(repack_tmp.path()).unwrap();
            assert_eq!(
                repack_reader
                    .tensor_loc("mtp.0.ffn.experts.w2.weight")
                    .unwrap()
                    .shape,
                vec![2, 256, 48]
            );
            assert!(repack_reader.contains("mtp.0.main_proj.weight"));
            let mtp_w2 = repack_reader
                .load_packed_slab_experts("mtp.0.ffn", "w2", MoeMatrixFormat::T16K3, 8, 256, 256, 2)
                .unwrap();
            assert!(matches!(mtp_w2, Dsv41ExpertWeight::T16K3 { .. }));
        }
    }
}
