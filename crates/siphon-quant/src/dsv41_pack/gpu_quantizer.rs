//! GPU-first (CUDA on Linux/Windows) / CPU-fallback AbsVQ slab quantizer reused by both
//! [`super::pack_dsv41_checkpoint`] and the streaming quantization evaluator in `dsv41_eval`.

use anyhow::{Result, bail};

use crate::dsv41_ldlq::{
    LayerLdlqFactors, LdlqExpertProj, OutputGainMode, quantize_nvfp4_slab_block256_ldlq,
    quantize_nvfp4_slab_full_ldlq,
};
use siphon_runtime::absvq::{
    MoeMatrixFormat, quantize_nvfp4_slab_to_absvq4d256, quantize_nvfp4_slab_to_absvq8d16,
    quantize_nvfp4_slab_to_absvq8d256, quantize_nvfp4_slab_to_absvq4096,
};

#[cfg(any(target_os = "linux", target_os = "windows"))]
use std::fs;

#[cfg(any(target_os = "linux", target_os = "windows"))]
use anyhow::{Context as _, ensure};

#[cfg(any(target_os = "linux", target_os = "windows"))]
use siphon_runtime::{
    Gpu, KernelArgs,
    absvq::{ABSVQ_4D256_CB, ABSVQ_8D16_CB, ABSVQ_8D256_CB, ABSVQ_4096_CB},
    load_module,
};

#[cfg(any(target_os = "linux", target_os = "windows"))]
pub(super) struct GpuAbsVqPacker {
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
    pub(super) fn new(device_ordinal: usize) -> Result<Self> {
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
    pub(super) fn quantize_slab(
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
        reason = "quantizes a contiguous NVFP4 routed-expert slab on CUDA GPU using Hybrid Hessian LDLQ with explicit T16Codebook"
    )]
    pub(super) fn quantize_slab_hybrid_ldlq_with_gain_cb(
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
        t16_codebook: super::T16Codebook,
    ) -> Result<(Vec<u8>, Vec<u8>, bool)> {
        let codebooks = crate::dsv41_ldlq_gpu::GpuAbsVqCodebooks {
            four_d_256: &self.cb_4d256,
            eight_d_4096: &self.cb_4096,
            eight_d_256: &self.cb_8d256,
            eight_d_16: &self.cb_8d16,
        };
        match proj {
            LdlqExpertProj::W1 | LdlqExpertProj::W3 => {
                self.ldlq.quantize_nvfp4_slab_full_ldlq_with_codebook(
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
                    t16_codebook,
                )
            }
            LdlqExpertProj::W2 => self.ldlq.quantize_nvfp4_slab_block256_ldlq_with_codebook(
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
                t16_codebook,
            ),
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "quantizes one contiguous NVFP4 routed-expert slab on CUDA GPU using unweighted T16/QTIP with optional GPU output-gain"
    )]
    pub(super) fn quantize_slab_unweighted_with_gain(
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
        t16_codebook: super::T16Codebook,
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
            t16_codebook,
        )
    }
}

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
pub(super) struct GpuAbsVqPacker;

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
        self.quantize_nvfp4_slab_with_gain_cb(
            fmt,
            nvfp4_q,
            nvfp4_s,
            gs2,
            n_experts,
            out_dim,
            in_dim,
            group_shift,
            output_gain,
            super::T16Codebook::BatesS10,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "quantizes a contiguous NVFP4 expert slab to AbsVQ/QTIP/T16 with explicit T16Codebook"
    )]
    pub(crate) fn quantize_nvfp4_slab_with_gain_cb(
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
        t16_codebook: super::T16Codebook,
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
                    t16_codebook,
                );
            }
        }
        #[cfg(not(any(target_os = "linux", target_os = "windows")))]
        let _ = (&self.gpu, output_gain, t16_codebook);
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
                siphon_runtime::qtip::quantize_nvfp4_slab_to_qtip_v2(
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
                siphon_runtime::t16::quantize_nvfp4_slab_to_t16(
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
        self.quantize_nvfp4_slab_hybrid_ldlq_with_gain_cb(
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
            super::T16Codebook::BatesS10,
        )
    }

    /// Quantizes a contiguous NVFP4 expert slab using Hybrid Hessian LDLQ and an explicit
    /// [`super::T16Codebook`].
    #[expect(
        clippy::too_many_arguments,
        reason = "quantizes a contiguous NVFP4 expert slab with Hybrid Hessian LDLQ and explicit T16Codebook"
    )]
    pub(crate) fn quantize_nvfp4_slab_hybrid_ldlq_with_gain_cb(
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
        t16_codebook: super::T16Codebook,
    ) -> Result<(Vec<u8>, Vec<u8>, bool)> {
        #[cfg(any(target_os = "linux", target_os = "windows"))]
        if let Some(ref gpu) = self.gpu
            && fmt.rotated_chunk_bytes().is_some()
        {
            return gpu.quantize_slab_hybrid_ldlq_with_gain_cb(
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
                t16_codebook,
            );
        }
        #[cfg(not(any(target_os = "linux", target_os = "windows")))]
        let _ = (&self.gpu, output_gain, t16_codebook);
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
