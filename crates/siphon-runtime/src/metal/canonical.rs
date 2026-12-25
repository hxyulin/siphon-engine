//! Shared canonical `laminar_*` Apple Silicon Metal dispatch helpers, pipeline subsets, and
//! `#[repr(C)]` parameter ABI structs used by `decoder_engine::metal` and
//! `decoder_engine::dflash_metal`.

use anyhow::Result;
use siphon_kernels::{
    LaminarNvfp4GateUp2rParams, LaminarNvfp4GateUpM4Params, LaminarNvfp4Gemm4rParams,
    LaminarNvfp4GemmM4Params,
};

use super::device::{MetalBuffer, MetalCmdEncoder, MetalDevice, MetalLibrary, MetalPipeline};
use crate::linear_weights::Nvfp4Linear;

/// Canonical `W4A16_NVFP4` linear, fused QKVG, fused gate+up+SwiGLU, and LM-head Metal
/// compute pipelines (including fast `4r_h4` / `2r_h4` decode+verify and Apple10 Metal 4
/// double-buffered `matmul2d` prefill tiers).
pub(crate) struct Nvfp4LinearPipelines {
    pub(crate) gemv_nvfp4: MetalPipeline,
    pub(crate) gemv_nvfp4_add: MetalPipeline,
    pub(crate) gemm_nvfp4: MetalPipeline,
    pub(crate) gemm_nvfp4_add: MetalPipeline,
    pub(crate) gemm_nvfp4_prefill: MetalPipeline,
    pub(crate) gemv_nvfp4_qkvg: MetalPipeline,
    pub(crate) gemm_nvfp4_qkvg: MetalPipeline,
    pub(crate) gemm_nvfp4_prefill_qkvg: MetalPipeline,
    pub(crate) gemv_nvfp4_gate_up_swiglu: MetalPipeline,
    pub(crate) gemm_nvfp4_gate_up_swiglu: MetalPipeline,
    pub(crate) gemm_nvfp4_prefill_gate_up_swiglu: MetalPipeline,
    pub(crate) lm_head_nvfp4: MetalPipeline,
    pub(crate) lm_head_nvfp4_m1: MetalPipeline,
    pub(crate) lm_head_nvfp4_fast_m1: MetalPipeline,
    pub(crate) lm_head_nvfp4_fast_m2_8: Option<MetalPipeline>,
    pub(crate) gemm_4r_bf16: [MetalPipeline; 8],
    pub(crate) gate_up_2r_bf16: [MetalPipeline; 8],
    pub(crate) gemm_fast_u4_16l1r_t1: MetalPipeline,
    pub(crate) gemm_fast_u2_16l1r_t1: MetalPipeline,
    pub(crate) gemm_alu_32l1r_32_t1: MetalPipeline,
    pub(crate) gemm_alu_coop64_2r: [MetalPipeline; 5], // t2..=t6
    pub(crate) gemm_fast_32l4r: [MetalPipeline; 5],    // t2..=t6
    pub(crate) gemm_fast_32l2r: [MetalPipeline; 7],    // t2..=t8
    pub(crate) gemm_m4_sk4_8x16: Option<MetalPipeline>,
    pub(crate) gemm_m4_sk7_8x16: Option<MetalPipeline>,
    pub(crate) gemm_m4_sk14_8x16: Option<MetalPipeline>,
    pub(crate) gemm_m4_64x32: Option<MetalPipeline>,
    pub(crate) gemm_m4_128x64: Option<MetalPipeline>,
    pub(crate) gemm_m4_64x32x128_db: Option<MetalPipeline>,
    pub(crate) gemm_m4_128x32x128_db: Option<MetalPipeline>,
    pub(crate) gemm_m4_256x32x256_sb: Option<MetalPipeline>,
    pub(crate) gemm_m4_256x32x256_db: Option<MetalPipeline>,
    pub(crate) gate_up_m4_64x32: Option<MetalPipeline>,
    pub(crate) gate_up_m4_128x64: Option<MetalPipeline>,
}

impl Nvfp4LinearPipelines {
    /// Compiles all canonical `W4A16_NVFP4` linear + fused QKVG + fused gate-up + LM-head
    /// pipelines (plus `4r_h4`/`2r_h4` and Metal 4 `matmul2d` fast tiers) from `lib`.
    #[expect(
        clippy::too_many_lines,
        reason = "Compiles canonical, 4r_h4/2r_h4, and Metal 4 matmul2d NVFP4 pipelines with PSO hints."
    )]
    pub(crate) fn compile(dev: &MetalDevice, lib: &MetalLibrary) -> Result<Self> {
        const LINEAR_IMM_MASK: u32 = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 4);
        const GATE_UP_IMM_MASK: u32 =
            (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 4) | (1 << 6);
        // QKVG buffers: 0..=8 read-only (x + 4*(w, sc)), 9..=12 mutable outputs, 13 constant params.
        const QKVG_IMM_MASK: u32 = 0x01FF | (1 << 13);

        let compile_specs = |specs: &[(&str, u32, u32)]| -> Result<Vec<MetalPipeline>> {
            if lib.archive_loaded() || specs.len() <= 2 {
                return specs
                    .iter()
                    .map(|&(name, max_tg, imm_mask)| {
                        dev.create_pipeline_with_opts(lib, name, true, max_tg, imm_mask, &[])
                    })
                    .collect();
            }
            let n_workers = std::thread::available_parallelism()
                .map_or(4, std::num::NonZeroUsize::get)
                .clamp(1, 8)
                .min(specs.len());
            let chunk = specs.len().div_ceil(n_workers);
            std::thread::scope(|s| {
                let handles: Vec<_> = specs
                    .chunks(chunk)
                    .map(|part| {
                        s.spawn(move || -> Result<Vec<MetalPipeline>> {
                            part.iter()
                                .map(|&(name, max_tg, imm_mask)| {
                                    dev.create_pipeline_with_opts(
                                        lib,
                                        name,
                                        true,
                                        max_tg,
                                        imm_mask,
                                        &[],
                                    )
                                })
                                .collect()
                        })
                    })
                    .collect();
                let mut out = Vec::with_capacity(specs.len());
                for h in handles {
                    let part = h
                        .join()
                        .map_err(|_| anyhow::anyhow!("Metal PSO worker thread panicked"))??;
                    out.extend(part);
                }
                Ok(out)
            })
        };

        let is_m4 = lib.is_metal4();
        let small_m_tg_single = if is_m4 { 256 } else { 64 };
        let small_m_tg_other = if is_m4 { 256 } else { 128 };
        let names_4r: [String; 8] =
            std::array::from_fn(|i| format!("laminar_nvfp4_gemm_4r_h4_bf16_t{}", i + 1));
        let names_2r: [String; 8] =
            std::array::from_fn(|i| format!("laminar_nvfp4_gate_up_swiglu_2r_h4_bf16_t{}", i + 1));
        let names_alu_coop64_2r: [String; 5] =
            std::array::from_fn(|i| format!("laminar_nvfp4_gemm_alu_coop64_2r_t{}", i + 2));
        let names_fast_32l4r: [String; 5] =
            std::array::from_fn(|i| format!("laminar_nvfp4_gemm_fast_32l4r_t{}", i + 2));
        let names_fast_32l2r: [String; 7] =
            std::array::from_fn(|i| format!("laminar_nvfp4_gemm_fast_32l2r_t{}", i + 2));
        let mut specs: Vec<(&str, u32, u32)> = vec![
            ("laminar_gemv_nvfp4_bf16", 128, LINEAR_IMM_MASK),
            ("laminar_gemv_nvfp4_bf16_add", 128, LINEAR_IMM_MASK),
            (
                "laminar_gemm_nvfp4_bf16",
                small_m_tg_single,
                LINEAR_IMM_MASK,
            ),
            (
                "laminar_gemm_nvfp4_bf16_add",
                small_m_tg_single,
                LINEAR_IMM_MASK,
            ),
            ("laminar_gemm_nvfp4_prefill_bf16", 128, LINEAR_IMM_MASK),
            ("laminar_gemv_nvfp4_qkvg_bf16", 128, QKVG_IMM_MASK),
            (
                "laminar_gemm_nvfp4_qkvg_bf16",
                small_m_tg_other,
                QKVG_IMM_MASK,
            ),
            ("laminar_gemm_nvfp4_prefill_qkvg_bf16", 128, QKVG_IMM_MASK),
            (
                "laminar_gemv_nvfp4_gate_up_swiglu_bf16",
                128,
                GATE_UP_IMM_MASK,
            ),
            (
                "laminar_gemm_nvfp4_gate_up_swiglu_bf16",
                small_m_tg_other,
                GATE_UP_IMM_MASK,
            ),
            (
                "laminar_gemm_nvfp4_prefill_gate_up_swiglu_bf16",
                256,
                GATE_UP_IMM_MASK,
            ),
            (
                "laminar_lm_head_nvfp4_f32",
                small_m_tg_other,
                LINEAR_IMM_MASK,
            ),
            ("laminar_lm_head_nvfp4_f32_m1", 128, LINEAR_IMM_MASK),
            ("laminar_lm_head_nvfp4_f32_fast_m1", 256, LINEAR_IMM_MASK),
        ];
        for n in &names_4r {
            specs.push((n.as_str(), 128, LINEAR_IMM_MASK));
        }
        for n in &names_2r {
            specs.push((n.as_str(), 128, GATE_UP_IMM_MASK));
        }
        specs.push(("laminar_nvfp4_gemm_fast_u4_16l1r_t1", 128, LINEAR_IMM_MASK));
        specs.push(("laminar_nvfp4_gemm_fast_u2_16l1r_t1", 128, LINEAR_IMM_MASK));
        specs.push(("laminar_nvfp4_gemm_alu_32l1r_32_t1", 32, LINEAR_IMM_MASK));
        for n in &names_alu_coop64_2r {
            specs.push((n.as_str(), 64, LINEAR_IMM_MASK));
        }
        for n in &names_fast_32l4r {
            specs.push((n.as_str(), 128, LINEAR_IMM_MASK));
        }
        for n in &names_fast_32l2r {
            specs.push((n.as_str(), 128, LINEAR_IMM_MASK));
        }
        if is_m4 {
            specs.push((
                "laminar_nvfp4_gemm_m4_alu_sk4_8x16x64",
                128,
                LINEAR_IMM_MASK,
            ));
            specs.push((
                "laminar_nvfp4_gemm_m4_alu_sk7_8x16x64",
                224,
                LINEAR_IMM_MASK,
            ));
            specs.push((
                "laminar_nvfp4_gemm_m4_alu_sk14_8x16x64",
                448,
                LINEAR_IMM_MASK,
            ));
            specs.push(("laminar_nvfp4_gemm_m4_64x32x64", 128, LINEAR_IMM_MASK));
            specs.push(("laminar_nvfp4_gemm_m4_128x64x64", 128, LINEAR_IMM_MASK));
            specs.push(("laminar_nvfp4_gemm_m4_64x32x128_db", 128, LINEAR_IMM_MASK));
            specs.push(("laminar_nvfp4_gemm_m4_128x32x128_db", 128, LINEAR_IMM_MASK));
            specs.push(("laminar_nvfp4_gemm_m4_256x32x256_sb", 128, LINEAR_IMM_MASK));
            specs.push(("laminar_nvfp4_gemm_m4_256x32x256_db", 128, LINEAR_IMM_MASK));
            specs.push((
                "laminar_nvfp4_gate_up_swiglu_m4_64x32x64",
                128,
                GATE_UP_IMM_MASK,
            ));
            specs.push((
                "laminar_nvfp4_gate_up_swiglu_m4_128x64x64",
                128,
                GATE_UP_IMM_MASK,
            ));
            specs.push(("laminar_lm_head_nvfp4_f32_fast_m2_8", 192, LINEAR_IMM_MASK));
        }
        let mut iter = compile_specs(&specs)?.into_iter();
        let mut next = || iter.next().expect("compiled pipeline slot");
        Ok(Self {
            gemv_nvfp4: next(),
            gemv_nvfp4_add: next(),
            gemm_nvfp4: next(),
            gemm_nvfp4_add: next(),
            gemm_nvfp4_prefill: next(),
            gemv_nvfp4_qkvg: next(),
            gemm_nvfp4_qkvg: next(),
            gemm_nvfp4_prefill_qkvg: next(),
            gemv_nvfp4_gate_up_swiglu: next(),
            gemm_nvfp4_gate_up_swiglu: next(),
            gemm_nvfp4_prefill_gate_up_swiglu: next(),
            lm_head_nvfp4: next(),
            lm_head_nvfp4_m1: next(),
            lm_head_nvfp4_fast_m1: next(),
            gemm_4r_bf16: std::array::from_fn(|_| next()),
            gate_up_2r_bf16: std::array::from_fn(|_| next()),
            gemm_fast_u4_16l1r_t1: next(),
            gemm_fast_u2_16l1r_t1: next(),
            gemm_alu_32l1r_32_t1: next(),
            gemm_alu_coop64_2r: std::array::from_fn(|_| next()),
            gemm_fast_32l4r: std::array::from_fn(|_| next()),
            gemm_fast_32l2r: std::array::from_fn(|_| next()),
            gemm_m4_sk4_8x16: is_m4.then(&mut next),
            gemm_m4_sk7_8x16: is_m4.then(&mut next),
            gemm_m4_sk14_8x16: is_m4.then(&mut next),
            gemm_m4_64x32: is_m4.then(&mut next),
            gemm_m4_128x64: is_m4.then(&mut next),
            gemm_m4_64x32x128_db: is_m4.then(&mut next),
            gemm_m4_128x32x128_db: is_m4.then(&mut next),
            gemm_m4_256x32x256_sb: is_m4.then(&mut next),
            gemm_m4_256x32x256_db: is_m4.then(&mut next),
            gate_up_m4_64x32: is_m4.then(&mut next),
            gate_up_m4_128x64: is_m4.then(&mut next),
            lm_head_nvfp4_fast_m2_8: is_m4.then(next),
        })
    }
}

/// Dispatches a canonical Metal compute pipeline with push-constant parameter struct `params`.
pub(crate) fn metal_dispatch<P: Copy>(
    cmd: &mut MetalCmdEncoder,
    pipe: &MetalPipeline,
    grid: [u32; 3],
    tg: [u32; 3],
    bufs: &[(&MetalBuffer, u64)],
    params: &P,
) {
    cmd.dispatch(
        pipe,
        (grid[0], grid[1], grid[2]),
        (tg[0], tg[1], tg[2]),
        bufs,
        Some(params),
    );
}

/// Dispatches canonical `W4A16_NVFP4` linear with explicit byte offsets on `x` and `y` and
/// optional in-place residual accumulation (`y += x @ W^T` when `add_inplace` is true).
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::many_single_char_names,
    reason = "Standard BLAS GEMM dimensions (x, w, y, m, n, k) plus Apple10 M=1..8 and Metal 4 prefill crossover dispatch."
)]
pub(crate) fn dispatch_nvfp4_linear_ex_offset(
    cmd: &mut MetalCmdEncoder,
    pipes: &Nvfp4LinearPipelines,
    is_metal4: bool,
    x: (&MetalBuffer, u64),
    w: &Nvfp4Linear<MetalBuffer>,
    y: (&MetalBuffer, u64),
    m: usize,
    add_inplace: bool,
) {
    let n = w.out_dim;
    let k = w.in_dim;
    if m == 0 || n == 0 {
        return;
    }
    let bufs = [x, (&w.w_u8, 0), (&w.sc_u8, 0), y];
    if is_metal4 && m >= 48 && k.is_multiple_of(64) {
        let m4_cfg = if m >= 448 && n >= 2048 && k >= 8192 {
            pipes
                .gemm_m4_256x32x256_db
                .as_ref()
                .map(|p| (p, 256u32, 32u32))
        } else if m >= 448 && n >= 4096 && k >= 2048 {
            pipes
                .gemm_m4_256x32x256_sb
                .as_ref()
                .map(|p| (p, 256u32, 32u32))
        } else if (m >= 192 && n >= 2048) || (m >= 128 && k >= 8192) || m >= 320 {
            pipes
                .gemm_m4_128x32x128_db
                .as_ref()
                .map(|p| (p, 128u32, 32u32))
        } else if (49..=192).contains(&m) {
            pipes
                .gemm_m4_64x32x128_db
                .as_ref()
                .map(|p| (p, 64u32, 32u32))
        } else {
            pipes.gemm_m4_64x32.as_ref().map(|p| (p, 64u32, 32u32))
        }
        .or_else(|| {
            if m >= 512 {
                pipes.gemm_m4_128x64.as_ref().map(|p| (p, 128u32, 64u32))
            } else {
                pipes.gemm_m4_64x32.as_ref().map(|p| (p, 64u32, 32u32))
            }
        });
        if let Some((pso, bm, bn)) = m4_cfg {
            metal_dispatch(
                cmd,
                pso,
                [(n as u32).div_ceil(bn), (m as u32).div_ceil(bm), 1],
                [128, 1, 1],
                &bufs,
                &LaminarNvfp4GemmM4Params {
                    m: m as u32,
                    n: n as u32,
                    k: k as u32,
                    gs2: w.gs2,
                    add_inplace: u32::from(add_inplace),
                },
            );
            return;
        }
    }
    // Autotuned Apple10 M5 Max NVFP4 crossover (SLC-cold `laminar bench-metal --dtype nvfp4`):
    // - M=1: N<=3072 -> zero-FP4-LUT `alu_32l1r_32_t1` (281-533 GB/s); K<=1024 ->
    //   `fast_u2_16l1r_t1` (506 GB/s); add_inplace -> `fast_u4_16l1r_t1`; else `gemv_nvfp4` (545 GB/s).
    // - M=2..=4: small-N (`<=2048`) -> `alu_coop64_2r_t{M}` (218-314 GB/s); wide/short-K ->
    //   `fast_32l4r_t{M}` (414-464 GB/s); else `4r_h4_bf16_t{M}` (462 GB/s).
    // - M=5..=8: M<=6 && K>=8192 -> `fast_32l4r_t{M}` (407 GB/s); M<=6 && N<=576 ->
    //   `alu_coop64_2r_t{M}` (188 GB/s); else Metal 4 ALU `8x16x64` Split-K (`alu_sk4` K<=1536,
    //   `alu_sk14` N<=2048, `alu_sk7` else: 156-442 GB/s).
    // - M>=48: Metal 4 64x32x128_db / 128x32x128_db / 256x32x256_{sb,db} (50-55.4 TFLOP/s).
    if m == 1 && k.is_multiple_of(16) && (n <= 3072 || k <= 1024 || add_inplace) {
        let params = LaminarNvfp4Gemm4rParams {
            n: n as u32,
            k: k as u32,
            gs2: w.gs2,
            add_inplace: u32::from(add_inplace),
        };
        if n <= 3072 {
            metal_dispatch(
                cmd,
                &pipes.gemm_alu_32l1r_32_t1,
                [n as u32, 1, 1],
                [32, 1, 1],
                &bufs,
                &params,
            );
            return;
        }
        let pipe = if k <= 1024 {
            &pipes.gemm_fast_u2_16l1r_t1
        } else {
            &pipes.gemm_fast_u4_16l1r_t1
        };
        metal_dispatch(
            cmd,
            pipe,
            [(n as u32).div_ceil(8), 1, 1],
            [128, 1, 1],
            &bufs,
            &params,
        );
        return;
    }
    if (2..=4).contains(&m) && k.is_multiple_of(16) {
        let params = LaminarNvfp4Gemm4rParams {
            n: n as u32,
            k: k as u32,
            gs2: w.gs2,
            add_inplace: u32::from(add_inplace),
        };
        if n <= 2048 {
            metal_dispatch(
                cmd,
                &pipes.gemm_alu_coop64_2r[m - 2],
                [(n as u32).div_ceil(2), 1, 1],
                [64, 1, 1],
                &bufs,
                &params,
            );
            return;
        }
        if k >= 8192 || k <= 1024 || !k.is_multiple_of(256) {
            metal_dispatch(
                cmd,
                &pipes.gemm_fast_32l4r[m - 2],
                [(n as u32).div_ceil(16), 1, 1],
                [128, 1, 1],
                &bufs,
                &params,
            );
            return;
        }
        metal_dispatch(
            cmd,
            &pipes.gemm_4r_bf16[m - 1],
            [(n as u32).div_ceil(16), 1, 1],
            [128, 1, 1],
            &bufs,
            &params,
        );
        return;
    }
    if (5..=8).contains(&m) && k.is_multiple_of(16) {
        let params_4r = LaminarNvfp4Gemm4rParams {
            n: n as u32,
            k: k as u32,
            gs2: w.gs2,
            add_inplace: u32::from(add_inplace),
        };
        if m <= 6 && k >= 8192 {
            metal_dispatch(
                cmd,
                &pipes.gemm_fast_32l4r[m - 2],
                [(n as u32).div_ceil(16), 1, 1],
                [128, 1, 1],
                &bufs,
                &params_4r,
            );
            return;
        }
        if m <= 6 && n <= 576 {
            metal_dispatch(
                cmd,
                &pipes.gemm_alu_coop64_2r[m - 2],
                [(n as u32).div_ceil(2), 1, 1],
                [64, 1, 1],
                &bufs,
                &params_4r,
            );
            return;
        }
        if is_metal4 {
            let m4_pick = if k <= 1536 {
                pipes.gemm_m4_sk4_8x16.as_ref().map(|p| (p, 128u32))
            } else if n <= 2048 {
                pipes.gemm_m4_sk14_8x16.as_ref().map(|p| (p, 448u32))
            } else {
                pipes.gemm_m4_sk7_8x16.as_ref().map(|p| (p, 224u32))
            };
            if let Some((pso, tg_x)) = m4_pick {
                let params_m4 = LaminarNvfp4GemmM4Params {
                    m: m as u32,
                    n: n as u32,
                    k: k as u32,
                    gs2: w.gs2,
                    add_inplace: u32::from(add_inplace),
                };
                metal_dispatch(
                    cmd,
                    pso,
                    [(n as u32).div_ceil(16), (m as u32).div_ceil(8), 1],
                    [tg_x, 1, 1],
                    &bufs,
                    &params_m4,
                );
                return;
            }
        }
        if m <= 6 {
            metal_dispatch(
                cmd,
                &pipes.gemm_fast_32l4r[m - 2],
                [(n as u32).div_ceil(16), 1, 1],
                [128, 1, 1],
                &bufs,
                &params_4r,
            );
        } else {
            metal_dispatch(
                cmd,
                &pipes.gemm_fast_32l2r[m - 2],
                [(n as u32).div_ceil(8), 1, 1],
                [128, 1, 1],
                &bufs,
                &params_4r,
            );
        }
        return;
    }
    if m == 1 {
        let pipe = if add_inplace {
            &pipes.gemv_nvfp4_add
        } else {
            &pipes.gemv_nvfp4
        };
        metal_dispatch(
            cmd,
            pipe,
            [(n as u32).div_ceil(8), 1, 1],
            [128, 1, 1],
            &bufs,
            &GemvNvfp4Params {
                gs2: w.gs2,
                n: n as u32,
                k: k as u32,
            },
        );
    } else if is_metal4 && m >= 64 && !add_inplace {
        metal_dispatch(
            cmd,
            &pipes.gemm_nvfp4_prefill,
            [(n as u32).div_ceil(64), (m as u32).div_ceil(128), 1],
            [128, 1, 1],
            &bufs,
            &GemmNvfp4Params {
                gs2: w.gs2,
                m: m as u32,
                n: n as u32,
                k: k as u32,
            },
        );
    } else {
        let tg_x = if is_metal4 { 256 } else { 64 };
        let pipe = if add_inplace {
            &pipes.gemm_nvfp4_add
        } else {
            &pipes.gemm_nvfp4
        };
        metal_dispatch(
            cmd,
            pipe,
            [(n as u32).div_ceil(16), (m as u32).div_ceil(16), 1],
            [tg_x, 1, 1],
            &bufs,
            &GemmNvfp4Params {
                gs2: w.gs2,
                m: m as u32,
                n: n as u32,
                k: k as u32,
            },
        );
    }
}

/// Dispatches fused 4-way canonical `W4A16_NVFP4` Q/K/V/Gate projection (`m == 1`, decode/verify,
/// or Metal 4 prefill GEMM).
#[expect(
    clippy::too_many_arguments,
    reason = "fused 4-way QKVG projection binds input, 4 NVFP4 weights, and 4 output buffers"
)]
pub(crate) fn dispatch_nvfp4_qkvg(
    cmd: &mut MetalCmdEncoder,
    pipes: &Nvfp4LinearPipelines,
    is_metal4: bool,
    x: &MetalBuffer,
    w_q: &Nvfp4Linear<MetalBuffer>,
    w_k: &Nvfp4Linear<MetalBuffer>,
    w_v: &Nvfp4Linear<MetalBuffer>,
    w_g: &Nvfp4Linear<MetalBuffer>,
    out_q: &MetalBuffer,
    out_k: &MetalBuffer,
    out_v: &MetalBuffer,
    out_g: &MetalBuffer,
    m: usize,
) {
    let n_q = w_q.out_dim as u32;
    let n_kv = w_k.out_dim as u32;
    let k = w_q.in_dim as u32;
    let bufs = [
        (x, 0),
        (&w_q.w_u8, 0),
        (&w_q.sc_u8, 0),
        (&w_k.w_u8, 0),
        (&w_k.sc_u8, 0),
        (&w_v.w_u8, 0),
        (&w_v.sc_u8, 0),
        (&w_g.w_u8, 0),
        (&w_g.sc_u8, 0),
        (out_q, 0),
        (out_k, 0),
        (out_v, 0),
        (out_g, 0),
    ];
    if m == 1 {
        let total_blks = n_q.div_ceil(8) * 2 + n_kv.div_ceil(8) * 2;
        metal_dispatch(
            cmd,
            &pipes.gemv_nvfp4_qkvg,
            [total_blks, 1, 1],
            [128, 1, 1],
            &bufs,
            &GemvQkvgParams {
                gs2_q: w_q.gs2,
                gs2_k: w_k.gs2,
                gs2_v: w_v.gs2,
                gs2_g: w_g.gs2,
                n_q,
                n_kv,
                k,
            },
        );
    } else {
        let (pipe, grid, tg) = if is_metal4 && m >= 64 {
            (
                &pipes.gemm_nvfp4_prefill_qkvg,
                [
                    n_q.div_ceil(64) * 2 + n_kv.div_ceil(64) * 2,
                    (m as u32).div_ceil(128),
                    1,
                ],
                [128, 1, 1],
            )
        } else if is_metal4 {
            (
                &pipes.gemm_nvfp4_qkvg,
                [
                    n_q.div_ceil(16) * 2 + n_kv.div_ceil(16) * 2,
                    (m as u32).div_ceil(16),
                    1,
                ],
                [256, 1, 1],
            )
        } else {
            (
                &pipes.gemm_nvfp4_qkvg,
                [
                    (n_q * 2 + n_kv * 2).div_ceil(32),
                    (m as u32).div_ceil(16),
                    1,
                ],
                [128, 1, 1],
            )
        };
        metal_dispatch(
            cmd,
            pipe,
            grid,
            tg,
            &bufs,
            &GemmQkvgParams {
                gs2_q: w_q.gs2,
                gs2_k: w_k.gs2,
                gs2_v: w_v.gs2,
                gs2_g: w_g.gs2,
                m: m as u32,
                n_q,
                n_kv,
                k,
            },
        );
    }
}

/// Dispatches fused canonical `W4A16_NVFP4` gate + up + SwiGLU (`2r_h4` decode/verify or
/// Apple10 Metal 4 double-buffered `matmul2d` prefill).
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::many_single_char_names,
    reason = "Standard fused gate/up GEMM (x, w_gate, w_up, y, m, n, k) across M5 Max autotuned tiers."
)]
pub(crate) fn dispatch_nvfp4_gate_up_swiglu(
    cmd: &mut MetalCmdEncoder,
    pipes: &Nvfp4LinearPipelines,
    is_metal4: bool,
    x: &MetalBuffer,
    w_gate: &Nvfp4Linear<MetalBuffer>,
    w_up: &Nvfp4Linear<MetalBuffer>,
    y: &MetalBuffer,
    m: usize,
) {
    let n = w_gate.out_dim;
    let k = w_gate.in_dim;
    if m == 0 || n == 0 {
        return;
    }
    if is_metal4 && m >= 48 && k.is_multiple_of(64) {
        let m4_cfg = if m >= 512 {
            pipes.gate_up_m4_128x64.as_ref().map(|p| (p, 128u32, 64u32))
        } else {
            pipes.gate_up_m4_64x32.as_ref().map(|p| (p, 64u32, 32u32))
        };
        if let Some((pso, bm, bn)) = m4_cfg {
            metal_dispatch(
                cmd,
                pso,
                [(n as u32).div_ceil(bn), (m as u32).div_ceil(bm), 1],
                [128, 1, 1],
                &[
                    (x, 0),
                    (&w_gate.w_u8, 0),
                    (&w_gate.sc_u8, 0),
                    (&w_up.w_u8, 0),
                    (&w_up.sc_u8, 0),
                    (y, 0),
                ],
                &LaminarNvfp4GateUpM4Params {
                    m: m as u32,
                    n: n as u32,
                    k: k as u32,
                    gs1: w_gate.gs2,
                    gs3: w_up.gs2,
                    limit: 0.0,
                },
            );
            return;
        }
    }
    if (2..=8).contains(&m) && k.is_multiple_of(256) {
        let params = LaminarNvfp4GateUp2rParams {
            n: n as u32,
            k: k as u32,
            gs1: w_gate.gs2,
            gs3: w_up.gs2,
            limit: 0.0,
        };
        let gx = (n as u32).div_ceil(8);
        metal_dispatch(
            cmd,
            &pipes.gate_up_2r_bf16[m - 1],
            [gx, 1, 1],
            [128, 1, 1],
            &[
                (x, 0),
                (&w_gate.w_u8, 0),
                (&w_gate.sc_u8, 0),
                (&w_up.w_u8, 0),
                (&w_up.sc_u8, 0),
                (y, 0),
            ],
            &params,
        );
        return;
    }
    if m == 1 {
        metal_dispatch(
            cmd,
            &pipes.gemv_nvfp4_gate_up_swiglu,
            [(n as u32).div_ceil(4), 1, 1],
            [128, 1, 1],
            &[
                (x, 0),
                (&w_gate.w_u8, 0),
                (&w_gate.sc_u8, 0),
                (&w_up.w_u8, 0),
                (&w_up.sc_u8, 0),
                (y, 0),
            ],
            &GemvGateUpParams {
                gs2_gate: w_gate.gs2,
                gs2_up: w_up.gs2,
                n: n as u32,
                k: k as u32,
            },
        );
    } else if is_metal4 && m >= 64 {
        // `laminar_gemm_nvfp4_prefill_gate_up_swiglu_bf16` uses `execution_simdgroups<8>` (256 threads).
        metal_dispatch(
            cmd,
            &pipes.gemm_nvfp4_prefill_gate_up_swiglu,
            [(n as u32).div_ceil(64), (m as u32).div_ceil(128), 1],
            [256, 1, 1],
            &[
                (x, 0),
                (&w_gate.w_u8, 0),
                (&w_gate.sc_u8, 0),
                (&w_up.w_u8, 0),
                (&w_up.sc_u8, 0),
                (y, 0),
            ],
            &GemmGateUpParams {
                gs2_gate: w_gate.gs2,
                gs2_up: w_up.gs2,
                m: m as u32,
                n: n as u32,
                k: k as u32,
            },
        );
    } else {
        let (bn, tg_x) = if is_metal4 { (16, 256) } else { (32, 128) };
        metal_dispatch(
            cmd,
            &pipes.gemm_nvfp4_gate_up_swiglu,
            [(n as u32).div_ceil(bn), (m as u32).div_ceil(16), 1],
            [tg_x, 1, 1],
            &[
                (x, 0),
                (&w_gate.w_u8, 0),
                (&w_gate.sc_u8, 0),
                (&w_up.w_u8, 0),
                (&w_up.sc_u8, 0),
                (y, 0),
            ],
            &GemmGateUpParams {
                gs2_gate: w_gate.gs2,
                gs2_up: w_up.gs2,
                m: m as u32,
                n: n as u32,
                k: k as u32,
            },
        );
    }
}

/// Dispatches canonical `W4A16_NVFP4` LM-head projection with explicit byte offsets on `x` and
/// `logits_f32`, preferring Apple10 zero-FP4-LUT (`M=1`, 569 GB/s) and Metal 4 Split-K (`M>=2`,
/// 475 GB/s) fast paths whenever `hidden % 16 == 0`.
#[expect(
    clippy::too_many_arguments,
    reason = "LM-head dispatch binds input, weight, output, geometry, and scaling parameters"
)]
pub(crate) fn dispatch_nvfp4_lm_head_offset(
    cmd: &mut MetalCmdEncoder,
    pipes: &Nvfp4LinearPipelines,
    is_metal4: bool,
    x: (&MetalBuffer, u64),
    lm_head: &Nvfp4Linear<MetalBuffer>,
    logits_f32: (&MetalBuffer, u64),
    rows: usize,
    vocab: usize,
    hidden: usize,
    out_mul: f32,
    softcap: f32,
) {
    let (pipe, grid_x, grid_y, tg_x) = if rows == 1 && hidden.is_multiple_of(16) {
        (
            &pipes.lm_head_nvfp4_fast_m1,
            (vocab as u32).div_ceil(16),
            1,
            256,
        )
    } else if rows >= 2
        && hidden.is_multiple_of(16)
        && is_metal4
        && let Some(ref fast_m2_8) = pipes.lm_head_nvfp4_fast_m2_8
    {
        (
            fast_m2_8,
            (vocab as u32).div_ceil(16),
            (rows as u32).div_ceil(8),
            192,
        )
    } else if rows == 1 {
        (&pipes.lm_head_nvfp4_m1, (vocab as u32).div_ceil(8), 1, 128)
    } else if is_metal4 {
        (
            &pipes.lm_head_nvfp4,
            (vocab as u32).div_ceil(16),
            (rows as u32).div_ceil(16),
            256,
        )
    } else {
        (
            &pipes.lm_head_nvfp4,
            (vocab as u32).div_ceil(64),
            (rows as u32).div_ceil(16),
            128,
        )
    };
    metal_dispatch(
        cmd,
        pipe,
        [grid_x, grid_y, 1],
        [tg_x, 1, 1],
        &[x, (&lm_head.w_u8, 0), (&lm_head.sc_u8, 0), logits_f32],
        &LmHeadParams {
            gs2: lm_head.gs2,
            out_mul,
            softcap,
            m: rows as u32,
            vocab: vocab as u32,
            k: hidden as u32,
        },
    );
}

/// Dispatches canonical dense BF16 GEMM (`laminar_gemm_bf16`, optionally accelerating small-N
/// multi-row projections via `laminar_gemm_bf16_small_n`).
#[expect(
    clippy::too_many_arguments,
    clippy::many_single_char_names,
    reason = "standard GEMM (x, w, y, m, n, k) parameters"
)]
pub(crate) fn dispatch_bf16_gemm(
    cmd: &mut MetalCmdEncoder,
    gemm_bf16: &MetalPipeline,
    gemm_bf16_small_n: Option<&MetalPipeline>,
    x: &MetalBuffer,
    w: &MetalBuffer,
    y: &MetalBuffer,
    m: usize,
    n: usize,
    k: usize,
) {
    if let Some(small_n) = gemm_bf16_small_n
        && m > 1
        && m <= 16
        && n <= 2048
        && k >= 1024
    {
        metal_dispatch(
            cmd,
            small_n,
            [(n as u32).div_ceil(4), (m as u32).div_ceil(2), 1],
            [256, 1, 1],
            &[(x, 0), (w, 0), (y, 0)],
            &GemmBf16Params {
                m: m as u32,
                n: n as u32,
                k: k as u32,
            },
        );
        return;
    }
    let (grid_x, grid_y) = if m == 1 {
        ((n as u32).div_ceil(4), 1)
    } else if m <= 16 && n <= 512 && k >= 1024 {
        (n as u32, m as u32)
    } else {
        ((n as u32).div_ceil(32), (m as u32).div_ceil(16))
    };
    metal_dispatch(
        cmd,
        gemm_bf16,
        [grid_x, grid_y, 1],
        [128, 1, 1],
        &[(x, 0), (w, 0), (y, 0)],
        &GemmBf16Params {
            m: m as u32,
            n: n as u32,
            k: k as u32,
        },
    );
}

#[cfg(test)]
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct EmbedParams {
    pub(crate) gs2: f32,
    pub(crate) eps: f32,
    pub(crate) hidden: u32,
    pub(crate) n_toks: u32,
    pub(crate) apply_norm: u32,
}

#[cfg(test)]
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct RmsNormParams {
    pub(crate) eps: f32,
    pub(crate) dim: u32,
    pub(crate) rows: u32,
    pub(crate) plus_one: u32,
}

#[cfg(test)]
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct PostNormAddRmsNormParams {
    pub(crate) post_eps: f32,
    pub(crate) next_eps: f32,
    pub(crate) dim: u32,
    pub(crate) rows: u32,
    pub(crate) do_next: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct GemvNvfp4Params {
    pub(crate) gs2: f32,
    pub(crate) n: u32,
    pub(crate) k: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct GemmNvfp4Params {
    pub(crate) gs2: f32,
    pub(crate) m: u32,
    pub(crate) n: u32,
    pub(crate) k: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct GemvQkvgParams {
    pub(crate) gs2_q: f32,
    pub(crate) gs2_k: f32,
    pub(crate) gs2_v: f32,
    pub(crate) gs2_g: f32,
    pub(crate) n_q: u32,
    pub(crate) n_kv: u32,
    pub(crate) k: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct GemmQkvgParams {
    pub(crate) gs2_q: f32,
    pub(crate) gs2_k: f32,
    pub(crate) gs2_v: f32,
    pub(crate) gs2_g: f32,
    pub(crate) m: u32,
    pub(crate) n_q: u32,
    pub(crate) n_kv: u32,
    pub(crate) k: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct GemvGateUpParams {
    pub(crate) gs2_gate: f32,
    pub(crate) gs2_up: f32,
    pub(crate) n: u32,
    pub(crate) k: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct GemmGateUpParams {
    pub(crate) gs2_gate: f32,
    pub(crate) gs2_up: f32,
    pub(crate) m: u32,
    pub(crate) n: u32,
    pub(crate) k: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct GemmBf16Params {
    pub(crate) m: u32,
    pub(crate) n: u32,
    pub(crate) k: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct LmHeadParams {
    pub(crate) gs2: f32,
    pub(crate) out_mul: f32,
    pub(crate) softcap: f32,
    pub(crate) m: u32,
    pub(crate) vocab: u32,
    pub(crate) k: u32,
}

#[cfg(test)]
#[expect(
    dead_code,
    reason = "param structs verified via size_of in canonical Metal ABI unit test"
)]
mod abi_param_structs {
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) struct QkNormRopeKvBf16Params {
        pub(crate) pos0: u32,
        pub(crate) n_toks: u32,
        pub(crate) n_q: u32,
        pub(crate) n_kv: u32,
        pub(crate) head_dim: u32,
        pub(crate) eps: f32,
        pub(crate) rope_theta: f32,
        pub(crate) use_rope: u32,
        pub(crate) kv_cap: u32,
        pub(crate) is_ring: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) struct QkNormKvNvfp4Params {
        pub(crate) pos0: u32,
        pub(crate) n_toks: u32,
        pub(crate) n_q: u32,
        pub(crate) n_kv: u32,
        pub(crate) head_dim: u32,
        pub(crate) eps: f32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) struct GqaAttnBf16Params {
        pub(crate) pos0: u32,
        pub(crate) n_toks: u32,
        pub(crate) n_q: u32,
        pub(crate) n_kv: u32,
        pub(crate) head_dim: u32,
        pub(crate) scale: f32,
        pub(crate) window: u32,
        pub(crate) kv_cap: u32,
        pub(crate) is_ring: u32,
        pub(crate) use_gate: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) struct GqaAttnBf16SplitkParams {
        pub(crate) pos0: u32,
        pub(crate) n_toks: u32,
        pub(crate) n_q: u32,
        pub(crate) n_kv: u32,
        pub(crate) head_dim: u32,
        pub(crate) scale: f32,
        pub(crate) window: u32,
        pub(crate) kv_cap: u32,
        pub(crate) is_ring: u32,
        pub(crate) n_splits: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) struct GqaAttnNvfp4SplitkParams {
        pub(crate) pos0: u32,
        pub(crate) n_toks: u32,
        pub(crate) n_q: u32,
        pub(crate) n_kv: u32,
        pub(crate) head_dim: u32,
        pub(crate) scale: f32,
        pub(crate) n_splits: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) struct GqaAttnSplitkReduceParams {
        pub(crate) n_toks: u32,
        pub(crate) n_q: u32,
        pub(crate) head_dim: u32,
        pub(crate) n_splits: u32,
        pub(crate) use_gate: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) struct QkNormRopeKvBf16BatchedParams {
        pub(crate) batch: u32,
        pub(crate) n_q: u32,
        pub(crate) n_kv: u32,
        pub(crate) head_dim: u32,
        pub(crate) eps: f32,
        pub(crate) rope_theta: f32,
        pub(crate) use_rope: u32,
        pub(crate) kv_cap: u32,
        pub(crate) is_ring: u32,
        pub(crate) slot_kv_stride: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) struct QkNormKvNvfp4BatchedParams {
        pub(crate) batch: u32,
        pub(crate) n_q: u32,
        pub(crate) n_kv: u32,
        pub(crate) head_dim: u32,
        pub(crate) eps: f32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) struct GqaAttnBf16BatchedParams {
        pub(crate) batch: u32,
        pub(crate) n_q: u32,
        pub(crate) n_kv: u32,
        pub(crate) head_dim: u32,
        pub(crate) scale: f32,
        pub(crate) window: u32,
        pub(crate) kv_cap: u32,
        pub(crate) is_ring: u32,
        pub(crate) use_gate: u32,
        pub(crate) slot_kv_stride: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) struct GqaAttnBf16BatchedSplitkParams {
        pub(crate) batch: u32,
        pub(crate) n_q: u32,
        pub(crate) n_kv: u32,
        pub(crate) head_dim: u32,
        pub(crate) scale: f32,
        pub(crate) window: u32,
        pub(crate) kv_cap: u32,
        pub(crate) is_ring: u32,
        pub(crate) n_splits: u32,
        pub(crate) slot_kv_stride: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) struct GqaAttnNvfp4SplitkBatchedParams {
        pub(crate) batch: u32,
        pub(crate) n_q: u32,
        pub(crate) n_kv: u32,
        pub(crate) head_dim: u32,
        pub(crate) scale: f32,
        pub(crate) n_splits: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) struct ElemParams {
        pub(crate) n_elems: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) struct DflashQkNormRopeKvParams {
        pub(crate) pos0: u32,
        pub(crate) n_toks: u32,
        pub(crate) n_q: u32,
        pub(crate) n_kv: u32,
        pub(crate) head_dim: u32,
        pub(crate) eps: f32,
        pub(crate) rope_theta: f32,
        pub(crate) kv_cap: u32,
        pub(crate) do_q: u32,
        pub(crate) write_kv: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) struct DflashConvParams {
        pub(crate) block_len: u32,
        pub(crate) hidden: u32,
        pub(crate) group_size: u32,
        pub(crate) side: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) struct DflashAttnParams {
        pub(crate) ctx_len: u32,
        pub(crate) blk_len: u32,
        pub(crate) n_q: u32,
        pub(crate) n_kv: u32,
        pub(crate) head_dim: u32,
        pub(crate) scale: f32,
        pub(crate) window: u32,
        pub(crate) kv_cap: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) struct TopkVocabParams {
        pub(crate) n_rows: u32,
        pub(crate) vocab: u32,
        pub(crate) k_top: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) struct SelectorScoreParams {
        pub(crate) anchor_tok: u32,
        pub(crate) n_slots: u32,
        pub(crate) top_k: u32,
        pub(crate) rank: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) struct PackTapsParams {
        pub(crate) n_toks: u32,
        pub(crate) hidden: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) struct ArgmaxParams {
        pub(crate) n_rows: u32,
        pub(crate) vocab: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) struct MoeRouterSigmoidBiasParams {
        pub(crate) num_tokens: u32,
        pub(crate) num_experts: u32,
        pub(crate) topk: u32,
        pub(crate) bias_on_logits: u32,
        pub(crate) routed_scale: f32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) struct MoeRouterGroupTopkParams {
        pub(crate) n_tokens: u32,
        pub(crate) num_experts: u32,
        pub(crate) top_k: u32,
        pub(crate) n_group: u32,
        pub(crate) topk_group: u32,
        pub(crate) scoring_mode: u32,
        pub(crate) has_bias: u32,
        pub(crate) renorm: u32,
        pub(crate) routed_scaling_factor: f32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) struct MoeBf16Params {
        pub(crate) num_tokens: u32,
        pub(crate) topk: u32,
        pub(crate) latent_dim: u32,
        pub(crate) hidden_dim: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) struct MoeNvfp4Params {
        pub(crate) num_tokens: u32,
        pub(crate) topk: u32,
        pub(crate) latent_dim: u32,
        pub(crate) hidden_dim: u32,
        pub(crate) global_scale: f32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) struct Mamba2Conv1dParams {
        pub(crate) n_toks: u32,
        pub(crate) channels: u32,
        pub(crate) kernel_size: u32,
        pub(crate) in_stride: u32,
        pub(crate) in_offset: u32,
        pub(crate) has_bias: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) struct Mamba2SsdScanParams {
        pub(crate) n_toks: u32,
        pub(crate) n_heads: u32,
        pub(crate) head_dim: u32,
        pub(crate) d_state: u32,
        pub(crate) n_groups: u32,
        pub(crate) dt_stride: u32,
        pub(crate) dt_offset: u32,
        pub(crate) dt_min: f32,
        pub(crate) dt_max: f32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) struct MambaRmsnormGatedParams {
        pub(crate) n_toks: u32,
        pub(crate) n_groups: u32,
        pub(crate) group_size: u32,
        pub(crate) gate_stride: u32,
        pub(crate) gate_offset: u32,
        pub(crate) eps: f32,
    }
}

#[cfg(test)]
use abi_param_structs::*;

#[cfg(test)]
mod tests {
    use std::{collections::HashMap, mem::size_of};

    use siphon_kernels::{
        KernelLaunchMeta, TargetArch, canonical_core_programs, emit_canonical_rust_param_structs,
    };

    use super::*;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum ScalarClass {
        F32,
        Int32,
    }

    fn classify_rust_scalar(rty: &str) -> ScalarClass {
        match rty {
            "f32" => ScalarClass::F32,
            "u32" | "i32" => ScalarClass::Int32,
            other => panic!("unexpected canonical Metal constant param scalar type `{other}`"),
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies all 30 canonical Metal param structs (35 canonical kernels) against Laminar KernelAbi and KernelLaunchMeta"
    )]
    fn metal_canonical_param_structs_match_laminar_kernel_abi_and_launch_meta() {
        use ScalarClass::{F32, Int32};

        let programs = canonical_core_programs();
        let by_name: HashMap<&str, _> = programs.iter().map(|p| (p.name.as_str(), p)).collect();
        let emitted_structs = emit_canonical_rust_param_structs(&programs);

        // Every single canonical `#[repr(C)]` param struct in `metal::canonical`:
        // (canonical kernel name, Rust param struct size, ordered scalar field types).
        let specs: &[(&str, usize, &[ScalarClass])] = &[
            (
                "laminar_embed_nvfp4_bf16",
                size_of::<EmbedParams>(),
                &[F32, F32, Int32, Int32, Int32],
            ),
            (
                "laminar_rmsnorm_bf16",
                size_of::<RmsNormParams>(),
                &[F32, Int32, Int32, Int32],
            ),
            (
                "laminar_post_norm_add_rmsnorm_bf16",
                size_of::<PostNormAddRmsNormParams>(),
                &[F32, F32, Int32, Int32, Int32],
            ),
            (
                "laminar_gemv_nvfp4_bf16",
                size_of::<GemvNvfp4Params>(),
                &[F32, Int32, Int32],
            ),
            (
                "laminar_gemm_nvfp4_bf16",
                size_of::<GemmNvfp4Params>(),
                &[F32, Int32, Int32, Int32],
            ),
            (
                "laminar_gemm_nvfp4_prefill_bf16",
                size_of::<GemmNvfp4Params>(),
                &[F32, Int32, Int32, Int32],
            ),
            (
                "laminar_gemv_nvfp4_qkvg_bf16",
                size_of::<GemvQkvgParams>(),
                &[F32, F32, F32, F32, Int32, Int32, Int32],
            ),
            (
                "laminar_gemm_nvfp4_qkvg_bf16",
                size_of::<GemmQkvgParams>(),
                &[F32, F32, F32, F32, Int32, Int32, Int32, Int32],
            ),
            (
                "laminar_gemm_nvfp4_prefill_qkvg_bf16",
                size_of::<GemmQkvgParams>(),
                &[F32, F32, F32, F32, Int32, Int32, Int32, Int32],
            ),
            (
                "laminar_gemv_nvfp4_gate_up_swiglu_bf16",
                size_of::<GemvGateUpParams>(),
                &[F32, F32, Int32, Int32],
            ),
            (
                "laminar_gemm_nvfp4_gate_up_swiglu_bf16",
                size_of::<GemmGateUpParams>(),
                &[F32, F32, Int32, Int32, Int32],
            ),
            (
                "laminar_gemm_nvfp4_prefill_gate_up_swiglu_bf16",
                size_of::<GemmGateUpParams>(),
                &[F32, F32, Int32, Int32, Int32],
            ),
            (
                "laminar_gemm_bf16",
                size_of::<GemmBf16Params>(),
                &[Int32, Int32, Int32],
            ),
            (
                "laminar_gemm_bf16_small_n",
                size_of::<GemmBf16Params>(),
                &[Int32, Int32, Int32],
            ),
            (
                "laminar_lm_head_nvfp4_f32",
                size_of::<LmHeadParams>(),
                &[F32, F32, F32, Int32, Int32, Int32],
            ),
            (
                "laminar_qk_norm_rope_kv_append_bf16",
                size_of::<QkNormRopeKvBf16Params>(),
                &[
                    Int32, Int32, Int32, Int32, Int32, F32, F32, Int32, Int32, Int32,
                ],
            ),
            (
                "laminar_qk_norm_kv_append_nvfp4",
                size_of::<QkNormKvNvfp4Params>(),
                &[Int32, Int32, Int32, Int32, Int32, F32],
            ),
            (
                "laminar_gqa_attn_bf16",
                size_of::<GqaAttnBf16Params>(),
                &[
                    Int32, Int32, Int32, Int32, Int32, F32, Int32, Int32, Int32, Int32,
                ],
            ),
            (
                "laminar_gqa_attn_bf16_splitk",
                size_of::<GqaAttnBf16SplitkParams>(),
                &[
                    Int32, Int32, Int32, Int32, Int32, F32, Int32, Int32, Int32, Int32,
                ],
            ),
            (
                "laminar_gqa_attn_nvfp4_splitk",
                size_of::<GqaAttnNvfp4SplitkParams>(),
                &[Int32, Int32, Int32, Int32, Int32, F32, Int32],
            ),
            (
                "laminar_gqa_attn_splitk_reduce",
                size_of::<GqaAttnSplitkReduceParams>(),
                &[Int32, Int32, Int32, Int32, Int32],
            ),
            (
                "laminar_qk_norm_rope_kv_append_bf16_batched",
                size_of::<QkNormRopeKvBf16BatchedParams>(),
                &[
                    Int32, Int32, Int32, Int32, F32, F32, Int32, Int32, Int32, Int32,
                ],
            ),
            (
                "laminar_qk_norm_kv_append_nvfp4_batched",
                size_of::<QkNormKvNvfp4BatchedParams>(),
                &[Int32, Int32, Int32, Int32, F32],
            ),
            (
                "laminar_gqa_attn_bf16_batched",
                size_of::<GqaAttnBf16BatchedParams>(),
                &[
                    Int32, Int32, Int32, Int32, F32, Int32, Int32, Int32, Int32, Int32,
                ],
            ),
            (
                "laminar_gqa_attn_bf16_batched_splitk",
                size_of::<GqaAttnBf16BatchedSplitkParams>(),
                &[
                    Int32, Int32, Int32, Int32, F32, Int32, Int32, Int32, Int32, Int32,
                ],
            ),
            (
                "laminar_gqa_attn_nvfp4_splitk_batched",
                size_of::<GqaAttnNvfp4SplitkBatchedParams>(),
                &[Int32, Int32, Int32, Int32, F32, Int32],
            ),
            ("laminar_swiglu_bf16", size_of::<ElemParams>(), &[Int32]),
            ("laminar_relu2_bf16", size_of::<ElemParams>(), &[Int32]),
            (
                "laminar_add_inplace_bf16",
                size_of::<ElemParams>(),
                &[Int32],
            ),
            (
                "laminar_moe_router_sigmoid_bias_topk",
                size_of::<MoeRouterSigmoidBiasParams>(),
                &[Int32, Int32, Int32, Int32, F32],
            ),
            (
                "laminar_moe_bf16_w1_relu2",
                size_of::<MoeBf16Params>(),
                &[Int32, Int32, Int32, Int32],
            ),
            (
                "laminar_moe_nvfp4_w1_relu2",
                size_of::<MoeNvfp4Params>(),
                &[Int32, Int32, Int32, Int32, F32],
            ),
            (
                "laminar_moe_bf16_down_combine",
                size_of::<MoeBf16Params>(),
                &[Int32, Int32, Int32, Int32],
            ),
            (
                "laminar_moe_nvfp4_w2_combine",
                size_of::<MoeNvfp4Params>(),
                &[Int32, Int32, Int32, Int32, F32],
            ),
            (
                "laminar_mamba2_conv1d_silu",
                size_of::<Mamba2Conv1dParams>(),
                &[Int32, Int32, Int32, Int32, Int32, Int32],
            ),
            (
                "laminar_mamba2_ssd_scan",
                size_of::<Mamba2SsdScanParams>(),
                &[Int32, Int32, Int32, Int32, Int32, Int32, Int32, F32, F32],
            ),
            (
                "laminar_mamba_rmsnorm_gated_bf16",
                size_of::<MambaRmsnormGatedParams>(),
                &[Int32, Int32, Int32, Int32, Int32, F32],
            ),
            (
                "laminar_dflash_qk_norm_rope_kv_append",
                size_of::<DflashQkNormRopeKvParams>(),
                &[
                    Int32, Int32, Int32, Int32, Int32, F32, F32, Int32, Int32, Int32,
                ],
            ),
            (
                "laminar_dflash_conv_apply",
                size_of::<DflashConvParams>(),
                &[Int32, Int32, Int32, Int32],
            ),
            (
                "laminar_dflash_attn_bf16",
                size_of::<DflashAttnParams>(),
                &[Int32, Int32, Int32, Int32, Int32, F32, Int32, Int32],
            ),
            (
                "laminar_dflash_topk_vocab",
                size_of::<TopkVocabParams>(),
                &[Int32, Int32, Int32],
            ),
            (
                "laminar_dflash_selector_score",
                size_of::<SelectorScoreParams>(),
                &[Int32, Int32, Int32, Int32],
            ),
            (
                "laminar_dflash_pack_taps",
                size_of::<PackTapsParams>(),
                &[Int32, Int32],
            ),
            (
                "laminar_argmax_f32",
                size_of::<ArgmaxParams>(),
                &[Int32, Int32],
            ),
        ];

        for &(kernel_name, rust_bytes, expected_fields) in specs {
            let prog = by_name
                .get(kernel_name)
                .unwrap_or_else(|| panic!("missing `{kernel_name}` in canonical_core_programs()"));
            let abi = prog
                .kernel_abi()
                .unwrap_or_else(|| panic!("`{kernel_name}` missing KernelAbi"));

            assert_eq!(
                rust_bytes,
                abi.rust_param_struct_size_bytes(),
                "Metal param struct size drift for `{kernel_name}`"
            );
            let actual_fields: Vec<ScalarClass> = abi
                .scalars()
                .map(|s| classify_rust_scalar(s.rust_type()))
                .collect();
            assert_eq!(
                actual_fields.as_slice(),
                expected_fields,
                "Metal param struct field count/order/type drift for `{kernel_name}`"
            );

            let meta =
                KernelLaunchMeta::from_program(prog, TargetArch::Metal).unwrap_or_else(|e| {
                    panic!("Metal KernelLaunchMeta failed for `{kernel_name}`: {e:#}")
                });
            assert_eq!(meta.symbol, kernel_name);
            assert_eq!(meta.backend, TargetArch::Metal);
            assert_eq!(meta.num_bindings, abi.buffers().count() as u32);
            assert_eq!(meta.push_constant_bytes as usize, rust_bytes);
            assert_eq!(meta.abi, abi);

            assert!(
                emitted_structs.contains(&format!(
                    "for `{kernel_name}` ({} buffer binding(s), {rust_bytes} bytes)",
                    meta.num_bindings
                )),
                "emit_canonical_rust_param_structs() header mismatch for `{kernel_name}`"
            );
        }
    }
}
