//! Built-in real Siphon kernel presets covering Qwen 4 MoE / Inkling 2 Mini decode,
//! speculative-verify GEMM, fused RMSNorm+MXFP8 quantization, SwiGLU, MoE combine, and
//! split-KV FP8 decode attention.

use crate::dsl::{
    epilogue::EpilogueOp,
    schedule::{
        LoadPolicy, MmaInst, OccupancyContract, PdlPolicy, PdlTrigger, ReduceScope, TileSchedule,
    },
    spec::{KernelBody, KernelProgram, QuantEncoding},
};

/// Canonical names of all 9 built-in Siphon kernel presets.
pub const PRESET_NAMES: &[&str] = &[
    "qwen4_nvfp4_gemv_k2048",
    "qwen4_nvfp4_gate_up_swiglu",
    "qwen4_bf16_tiled_gemm_verify",
    "qwen4_rms_norm_quant_mxfp8",
    "qwen4_moe_down_combine_nvfp4",
    "qwen4_qsa_decode_splitkv",
    "qwen4_nvfp4_tc_gemm_sm120",
    "qwen4_nvfp4_gemv_cluster16_sm120",
    "qwen4_experts_gate_up_nvfp4_decode",
];

/// Returns all 9 built-in Siphon kernel presets in canonical order.
#[must_use]
pub fn all_presets() -> Vec<KernelProgram> {
    vec![
        qwen4_nvfp4_gemv_k2048(),
        qwen4_nvfp4_gate_up_swiglu(),
        qwen4_bf16_tiled_gemm_verify(),
        qwen4_rms_norm_quant_mxfp8(),
        qwen4_moe_down_combine_nvfp4(),
        qwen4_qsa_decode_splitkv(),
        qwen4_nvfp4_tc_gemm_sm120(),
        qwen4_nvfp4_gemv_cluster16_sm120(),
        qwen4_experts_gate_up_nvfp4_decode(),
    ]
}

/// Looks up a built-in preset by exact name (case-sensitive).
#[must_use]
pub fn preset_by_name(name: &str) -> Option<KernelProgram> {
    match name {
        "qwen4_nvfp4_gemv_k2048" => Some(qwen4_nvfp4_gemv_k2048()),
        "qwen4_nvfp4_gate_up_swiglu" => Some(qwen4_nvfp4_gate_up_swiglu()),
        "qwen4_bf16_tiled_gemm_verify" => Some(qwen4_bf16_tiled_gemm_verify()),
        "qwen4_rms_norm_quant_mxfp8" => Some(qwen4_rms_norm_quant_mxfp8()),
        "qwen4_moe_down_combine_nvfp4" => Some(qwen4_moe_down_combine_nvfp4()),
        "qwen4_qsa_decode_splitkv" => Some(qwen4_qsa_decode_splitkv()),
        "qwen4_nvfp4_tc_gemm_sm120" => Some(qwen4_nvfp4_tc_gemm_sm120()),
        "qwen4_nvfp4_gemv_cluster16_sm120" => Some(qwen4_nvfp4_gemv_cluster16_sm120()),
        "qwen4_experts_gate_up_nvfp4_decode" => Some(qwen4_experts_gate_up_nvfp4_decode()),
        _ => None,
    }
}

/// Qwen 4 decode NVFP4 GEMV (`K = 2048`) with L2 evict-first streaming, 2-stage weight preload
/// ahead of branch-guarded `pdl_wait()`, outer scaling, and fused residual add.
#[must_use]
pub fn qwen4_nvfp4_gemv_k2048() -> KernelProgram {
    KernelProgram {
        name: "qwen4_nvfp4_gemv_k2048".to_owned(),
        body: KernelBody::QuantGemv {
            m: 2048,
            k: 2048,
            weight_enc: QuantEncoding::Nvfp4,
            act_enc: QuantEncoding::Bf16,
            out_enc: QuantEncoding::Bf16,
            grouped_experts: None,
        },
        schedule: TileSchedule {
            block_threads: 128,
            rows_per_warp: 4,
            tile_m: 16,
            tile_n: 1,
            tile_k: 256,
            split_k: 1,
            vec_bytes: 16,
            unroll: 4,
            load_policy: LoadPolicy::EvictFirstL2,
            stages: 2,
            preload_stages: 2,
            pdl: PdlPolicy {
                enabled: true,
                wait_after_preload: true,
                trigger: PdlTrigger::EarlyStage(1),
            },
            reduce_scope: ReduceScope::Warp,
            mma: MmaInst::None,
            occupancy: OccupancyContract {
                min_blocks_per_sm: 4,
                max_registers: Some(64),
                max_spills: 0,
                max_dynamic_smem: 8 * 1024,
            },
        },
        epilogue: vec![EpilogueOp::ScaleOuter, EpilogueOp::AddResidual],
        description: "Qwen 4 NVFP4 decode GEMV (K=2048) with L2 evict-first streaming, 2-stage weight preload before PDL wait, and fused residual add.".to_owned(),
    }
}

/// Qwen 4 fused NVFP4 gate+up SwiGLU projection (`hidden = 2048, intermediate = 6144`).
#[must_use]
pub fn qwen4_nvfp4_gate_up_swiglu() -> KernelProgram {
    KernelProgram {
        name: "qwen4_nvfp4_gate_up_swiglu".to_owned(),
        body: KernelBody::SwiGluFused {
            hidden: 2048,
            intermediate: 6144,
            weight_enc: QuantEncoding::Nvfp4,
            act_enc: QuantEncoding::Bf16,
            out_enc: QuantEncoding::Bf16,
            grouped_experts: None,
        },
        schedule: TileSchedule {
            block_threads: 128,
            rows_per_warp: 2,
            tile_m: 8,
            tile_n: 1,
            tile_k: 256,
            split_k: 1,
            vec_bytes: 16,
            unroll: 4,
            load_policy: LoadPolicy::EvictFirstL2,
            stages: 2,
            preload_stages: 2,
            pdl: PdlPolicy {
                enabled: true,
                wait_after_preload: true,
                trigger: PdlTrigger::BeforeEpilogue,
            },
            reduce_scope: ReduceScope::Warp,
            mma: MmaInst::None,
            occupancy: OccupancyContract {
                min_blocks_per_sm: 4,
                max_registers: Some(72),
                max_spills: 0,
                max_dynamic_smem: 8 * 1024,
            },
        },
        epilogue: vec![EpilogueOp::ScaleOuter, EpilogueOp::SiluMulGate],
        description: "Qwen 4 fused NVFP4 gate+up projection with inline SiLU*up SwiGLU activation and PDL weight preload.".to_owned(),
    }
}

/// Qwen 4 BF16 tiled GEMM for speculative verification / batched prefill using 2-stage `cp.async`
/// and `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`.
#[must_use]
pub fn qwen4_bf16_tiled_gemm_verify() -> KernelProgram {
    KernelProgram {
        name: "qwen4_bf16_tiled_gemm_verify".to_owned(),
        body: KernelBody::TiledGemm {
            m: 64,
            n: 2048,
            k: 2048,
            weight_enc: QuantEncoding::Bf16,
            act_enc: QuantEncoding::Bf16,
            out_enc: QuantEncoding::Bf16,
        },
        schedule: TileSchedule {
            block_threads: 128,
            rows_per_warp: 16,
            tile_m: 32,
            tile_n: 32,
            tile_k: 32,
            split_k: 1,
            vec_bytes: 16,
            unroll: 2,
            load_policy: LoadPolicy::CpAsync,
            stages: 2,
            preload_stages: 1,
            pdl: PdlPolicy::disabled(),
            reduce_scope: ReduceScope::Block,
            mma: MmaInst::CudaM16n8k16Bf16,
            occupancy: OccupancyContract {
                min_blocks_per_sm: 2,
                max_registers: Some(128),
                max_spills: 0,
                max_dynamic_smem: 16 * 1024,
            },
        },
        epilogue: vec![EpilogueOp::AddResidual],
        description: "Qwen 4 speculative-verify BF16 tiled GEMM with 2-stage cp.async SMEM pipeline and m16n8k16 Tensor Core MMA.".to_owned(),
    }
}

/// Qwen 4 fused residual-add + `(1 + weight)` RMSNorm + inline MXFP8 (UE8M0/32 + E4M3) quantizer.
#[must_use]
pub fn qwen4_rms_norm_quant_mxfp8() -> KernelProgram {
    KernelProgram {
        name: "qwen4_rms_norm_quant_mxfp8".to_owned(),
        body: KernelBody::RmsNorm {
            hidden: 2048,
            eps: 1e-6,
            one_plus_weight: true,
            residual_add: true,
        },
        schedule: TileSchedule {
            block_threads: 256,
            rows_per_warp: 1,
            tile_m: 1,
            tile_n: 2048,
            tile_k: 2048,
            split_k: 1,
            vec_bytes: 16,
            unroll: 4,
            load_policy: LoadPolicy::CachedCa,
            stages: 1,
            preload_stages: 0,
            pdl: PdlPolicy {
                enabled: true,
                wait_after_preload: false,
                trigger: PdlTrigger::BeforeEpilogue,
            },
            reduce_scope: ReduceScope::Block,
            mma: MmaInst::None,
            occupancy: OccupancyContract {
                min_blocks_per_sm: 4,
                max_registers: Some(48),
                max_spills: 0,
                max_dynamic_smem: 1024,
            },
        },
        epilogue: vec![EpilogueOp::QuantizeOut(QuantEncoding::Mxfp8)],
        description: "Qwen 4 fused residual-add + (1+w) RMSNorm with inline warp-32 MXFP8 (E4M3 + UE8M0) quantization epilogue.".to_owned(),
    }
}

/// Qwen 4 MoE top-8 expert NVFP4 down-projection + weighted scatter-add combine.
#[must_use]
pub fn qwen4_moe_down_combine_nvfp4() -> KernelProgram {
    KernelProgram {
        name: "qwen4_moe_down_combine_nvfp4".to_owned(),
        body: KernelBody::MoeCombine {
            hidden: 2048,
            top_k: 8,
            weight_enc: QuantEncoding::Nvfp4,
        },
        schedule: TileSchedule {
            block_threads: 128,
            rows_per_warp: 4,
            tile_m: 16,
            tile_n: 1,
            tile_k: 128,
            split_k: 1,
            vec_bytes: 16,
            unroll: 4,
            load_policy: LoadPolicy::EvictFirstL2,
            stages: 2,
            preload_stages: 2,
            pdl: PdlPolicy {
                enabled: true,
                wait_after_preload: true,
                trigger: PdlTrigger::AfterStore,
            },
            reduce_scope: ReduceScope::Warp,
            mma: MmaInst::None,
            occupancy: OccupancyContract {
                min_blocks_per_sm: 4,
                max_registers: Some(64),
                max_spills: 0,
                max_dynamic_smem: 2048,
            },
        },
        epilogue: vec![EpilogueOp::ScaleOuter, EpilogueOp::WeightedScatterAdd],
        description: "Qwen 4 MoE top-8 NVFP4 expert down-projection with outer scale and weighted atomic scatter-add combine.".to_owned(),
    }
}

/// Qwen 4 QSA split-KV FP8 E4M3 grouped-query attention decode kernel (`split_kv = 4`).
#[must_use]
pub fn qwen4_qsa_decode_splitkv() -> KernelProgram {
    KernelProgram {
        name: "qwen4_qsa_decode_splitkv".to_owned(),
        body: KernelBody::AttentionDecode {
            head_dim: 256,
            num_q_heads: 16,
            num_kv_heads: 2,
            kv_enc: QuantEncoding::Fp8E4m3,
            split_kv: 4,
        },
        schedule: TileSchedule {
            block_threads: 256,
            rows_per_warp: 1,
            tile_m: 1,
            tile_n: 256,
            tile_k: 64,
            split_k: 4,
            vec_bytes: 16,
            unroll: 4,
            load_policy: LoadPolicy::CachedCa,
            stages: 2,
            preload_stages: 1,
            pdl: PdlPolicy::disabled(),
            reduce_scope: ReduceScope::Warp,
            mma: MmaInst::None,
            occupancy: OccupancyContract {
                min_blocks_per_sm: 2,
                max_registers: Some(96),
                max_spills: 0,
                max_dynamic_smem: 2048,
            },
        },
        epilogue: Vec::new(),
        description: "Qwen 4 QSA split-KV (4x) FP8 E4M3 grouped-query decode attention with online softmax and partial LSE output.".to_owned(),
    }
}

/// Qwen 4 Blackwell `sm_120a` block-scaled NVFP4 Tensor Core GEMM (`m16n8k64` `mxf4nvf4`)
/// with 2-stage `cp.async` SMEM pipeline and clean Ada `sm_89` fallback.
#[must_use]
pub fn qwen4_nvfp4_tc_gemm_sm120() -> KernelProgram {
    KernelProgram {
        name: "qwen4_nvfp4_tc_gemm_sm120".to_owned(),
        body: KernelBody::TiledGemm {
            m: 64,
            n: 2048,
            k: 2048,
            weight_enc: QuantEncoding::Nvfp4,
            act_enc: QuantEncoding::Nvfp4,
            out_enc: QuantEncoding::Bf16,
        },
        schedule: TileSchedule {
            block_threads: 128,
            rows_per_warp: 16,
            tile_m: 32,
            tile_n: 32,
            tile_k: 64,
            split_k: 1,
            vec_bytes: 16,
            unroll: 2,
            load_policy: LoadPolicy::CpAsync,
            stages: 2,
            preload_stages: 1,
            pdl: PdlPolicy::disabled(),
            reduce_scope: ReduceScope::Block,
            mma: MmaInst::CudaMxf4Nvf4Sm120,
            occupancy: OccupancyContract {
                min_blocks_per_sm: 2,
                max_registers: None,
                max_spills: 0,
                max_dynamic_smem: 16 * 1024,
            },
        },
        epilogue: vec![EpilogueOp::ScaleOuter],
        description: "Qwen 4 Blackwell sm_120a block-scaled NVFP4 Tensor Core GEMM (mma.sync...mxf4nvf4 m16n8k64) with 2-stage cp.async pipeline and sm_89 fallback.".to_owned(),
    }
}

/// Qwen 4 Blackwell `sm_120a` 16-CTA cluster DSMEM cross-CTA split-K NVFP4 decode GEMV
/// with L2 evict-first weight preload, PDL overlap, and clean `SIPHON_CLUSTER16=0`/`sm_89` fallback.
#[must_use]
pub fn qwen4_nvfp4_gemv_cluster16_sm120() -> KernelProgram {
    KernelProgram {
        name: "qwen4_nvfp4_gemv_cluster16_sm120".to_owned(),
        body: KernelBody::QuantGemv {
            m: 2048,
            k: 2048,
            weight_enc: QuantEncoding::Nvfp4,
            act_enc: QuantEncoding::Bf16,
            out_enc: QuantEncoding::Bf16,
            grouped_experts: None,
        },
        schedule: TileSchedule {
            block_threads: 128,
            rows_per_warp: 2,
            tile_m: 8,
            tile_n: 1,
            tile_k: 256,
            split_k: 1,
            vec_bytes: 16,
            unroll: 4,
            load_policy: LoadPolicy::EvictFirstL2,
            stages: 2,
            preload_stages: 1,
            pdl: PdlPolicy {
                enabled: true,
                wait_after_preload: true,
                trigger: PdlTrigger::BeforeEpilogue,
            },
            reduce_scope: ReduceScope::Cluster { size: 16 },
            mma: MmaInst::None,
            occupancy: OccupancyContract {
                min_blocks_per_sm: 2,
                max_registers: None,
                max_spills: 0,
                max_dynamic_smem: 8 * 1024,
            },
        },
        epilogue: vec![EpilogueOp::ScaleOuter, EpilogueOp::AddResidual],
        description: "Qwen 4 Blackwell cluster16 DSMEM cross-CTA split-K NVFP4 decode GEMV with L2 evict-first streaming, PDL overlap, and SIPHON_CLUSTER16=0/sm_89 fallback.".to_owned(),
    }
}

/// Exact drop-in ABI-compatible Qwen 4 35B-A3B `B=1` decode routed expert gate+up+SwiGLU kernel
/// (`K = 2048, N = 512, top_k = 8`): zero SMEM, barrier-free direct-L1 `x`, L2 evict-first 256B
/// loads, immediate post-wait PDL trigger, and bit-exact BF16-rounded SwiGLU epilogue.
#[must_use]
pub fn qwen4_experts_gate_up_nvfp4_decode() -> KernelProgram {
    KernelProgram {
        name: "qwen4_experts_gate_up_nvfp4_decode".to_owned(),
        body: KernelBody::SwiGluFused {
            hidden: 2048,
            intermediate: 512,
            weight_enc: QuantEncoding::Nvfp4,
            act_enc: QuantEncoding::Bf16,
            out_enc: QuantEncoding::Bf16,
            grouped_experts: Some(8),
        },
        schedule: TileSchedule {
            block_threads: 128,
            rows_per_warp: 1,
            tile_m: 4,
            tile_n: 1,
            tile_k: 2048,
            split_k: 1,
            vec_bytes: 16,
            unroll: 4,
            load_policy: LoadPolicy::EvictFirstL2,
            stages: 2,
            preload_stages: 2,
            pdl: PdlPolicy {
                enabled: true,
                wait_after_preload: false,
                trigger: PdlTrigger::EarlyStage(0),
            },
            reduce_scope: ReduceScope::Warp,
            mma: MmaInst::None,
            occupancy: OccupancyContract {
                min_blocks_per_sm: 8,
                max_registers: None,
                max_spills: 0,
                max_dynamic_smem: 0,
            },
        },
        epilogue: vec![EpilogueOp::ScaleOuter, EpilogueOp::SiluMulGate],
        description: "Drop-in ABI-compatible Qwen 4 35B-A3B decode NVFP4 routed expert gate+up+SwiGLU (K=2048, N=512, top_k=8), zero SMEM, PDL-safe, 100% bit-exact.".to_owned(),
    }
}
