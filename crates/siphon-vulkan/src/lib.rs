//! Cross-vendor Intel (Arc/Battlemage/Lunar Lake), AMD (RDNA3/4), and NVIDIA Vulkan 1.3
//! compute [`GraphBackend`] foundation for Siphon.
//!
//! - [`probe`]: zero-dependency `dlopen` Vulkan ICD & `VK_KHR_cooperative_matrix` device probe.
//! - [`glsl`]: GLSL 4.60 subgroup & cooperative-matrix compute shader generator + SHA-256 SPIR-V
//!   disk cache (`~/.cache/siphon/kernels/vulkan/`).
//! - [`VulkanGraphBackend`]: implements [`siphon::graph::GraphBackend`], lowers/compiles
//!   a [`ModelGraph`]'s required compute shaders, and supports an opt-in CI software validation
//!   mode on hosts without a Vulkan ICD or SPIR-V compiler.

pub mod glsl;
pub mod probe;

use std::{collections::BTreeSet, path::PathBuf};

use anyhow::{Result, bail};
use siphon::graph::{
    BackendCaps, GraphBackend, GraphInputs, GraphOutputs, MemoryPlan, ModelGraph, OpKind,
    ReferenceCpuBackend,
};

pub use glsl::{
    CompiledShader, SPIRV_MAGIC, ShaderKind, VulkanKernelConfig, compile_or_cache_shader,
    default_cache_dir, generate_glsl, sha256_hex,
};
pub use probe::{
    VulkanDeviceInfo, VulkanDeviceType, VulkanVendor, probe_vulkan_devices, vulkan_icd_candidates,
};

/// Execution policy for [`VulkanGraphBackend::execute`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VulkanExecutionMode {
    /// Require a real Vulkan ICD physical device and compiled SPIR-V shaders.
    HardwareOnly,
    /// Opt-in CI/validation mode: generates & caches all required Vulkan GLSL/SPIR-V shaders,
    /// validates the static [`MemoryPlan`], and executes the lowered graph via
    /// [`ReferenceCpuBackend`] for end-to-end fusion and numerical parity testing.
    SoftwareValidation,
}

/// Cross-vendor Vulkan 1.3 compute backend implementing [`GraphBackend`].
#[derive(Debug, Clone)]
pub struct VulkanGraphBackend {
    devices: Vec<VulkanDeviceInfo>,
    selected_device: Option<usize>,
    kernel_config: VulkanKernelConfig,
    cache_dir: PathBuf,
    mode: VulkanExecutionMode,
    caps: BackendCaps,
}

impl VulkanGraphBackend {
    /// Probes available Vulkan ICD devices on this host and initializes a hardware-mode backend.
    pub fn new() -> Result<Self> {
        let devices = probe_vulkan_devices()?;
        let selected_device = devices.first().map(|d| d.device_index);
        let kernel_config = devices
            .first()
            .map_or_else(VulkanKernelConfig::default, VulkanKernelConfig::for_device);
        Ok(Self {
            devices,
            selected_device,
            kernel_config,
            cache_dir: default_cache_dir(),
            mode: VulkanExecutionMode::HardwareOnly,
            caps: BackendCaps::vulkan(),
        })
    }

    /// Creates an opt-in software validation instance suitable for CI environments without a
    /// Vulkan ICD or SPIR-V compiler installed.
    #[must_use]
    pub fn new_software_validation() -> Self {
        let devices = probe_vulkan_devices().unwrap_or_default();
        let selected_device = devices.first().map(|d| d.device_index);
        let kernel_config = devices
            .first()
            .map_or_else(VulkanKernelConfig::default, VulkanKernelConfig::for_device);
        Self {
            devices,
            selected_device,
            kernel_config,
            cache_dir: default_cache_dir(),
            mode: VulkanExecutionMode::SoftwareValidation,
            caps: BackendCaps::vulkan(),
        }
    }

    /// Overrides the shader/SPIR-V disk cache directory.
    #[must_use]
    pub fn with_cache_dir(mut self, dir: PathBuf) -> Self {
        self.cache_dir = dir;
        self
    }

    /// Overrides the [`VulkanKernelConfig`] used when generating GLSL 4.60 shaders.
    #[must_use]
    pub const fn with_kernel_config(mut self, cfg: VulkanKernelConfig) -> Self {
        self.kernel_config = cfg;
        self
    }

    /// Switches execution mode between [`VulkanExecutionMode::HardwareOnly`] and
    /// [`VulkanExecutionMode::SoftwareValidation`].
    #[must_use]
    pub const fn with_execution_mode(mut self, mode: VulkanExecutionMode) -> Self {
        self.mode = mode;
        self
    }

    /// Returns all Vulkan physical devices discovered by `dlopen` probing.
    #[must_use]
    pub fn devices(&self) -> &[VulkanDeviceInfo] {
        &self.devices
    }

    /// Returns the currently selected physical device, if any.
    #[must_use]
    pub fn active_device(&self) -> Option<&VulkanDeviceInfo> {
        let idx = self.selected_device?;
        self.devices.iter().find(|d| d.device_index == idx)
    }

    /// Returns the active [`VulkanKernelConfig`].
    #[must_use]
    pub const fn kernel_config(&self) -> &VulkanKernelConfig {
        &self.kernel_config
    }

    /// Inspects `graph` and generates/caches every Vulkan GLSL 4.60 / SPIR-V compute shader
    /// required by its operators.
    pub fn compile_graph_shaders(&self, graph: &ModelGraph) -> Result<Vec<CompiledShader>> {
        graph.validate()?;
        let mut required = BTreeSet::new();
        for node in &graph.nodes {
            match &node.op {
                OpKind::RmsNorm { .. } | OpKind::FusedRmsNormQuant { .. } => {
                    required.insert(ShaderKind::RmsNorm);
                }
                OpKind::FusedAddRmsNorm { .. } => {
                    required.insert(ShaderKind::FusedAddRmsNorm);
                }
                OpKind::Linear { .. } | OpKind::FusedLinearAdd { .. } | OpKind::LmHead { .. } => {
                    required.insert(ShaderKind::LinearGemv);
                    if self.kernel_config.use_coopmat {
                        required.insert(ShaderKind::LinearGemmCoopMat);
                    }
                }
                OpKind::FusedGateUpSilu { .. } => {
                    required.insert(ShaderKind::FusedGateUpSilu);
                    if self.kernel_config.use_coopmat {
                        required.insert(ShaderKind::LinearGemmCoopMat);
                    }
                }
                OpKind::MoeRoute { .. } => {
                    required.insert(ShaderKind::MoeRouteTopK);
                }
                _ => {}
            }
        }

        let mut compiled = Vec::with_capacity(required.len());
        for kind in required {
            compiled.push(compile_or_cache_shader(
                kind,
                &self.kernel_config,
                Some(&self.cache_dir),
            )?);
        }
        Ok(compiled)
    }
}

impl GraphBackend for VulkanGraphBackend {
    fn name(&self) -> &'static str {
        "vulkan"
    }

    fn caps(&self) -> BackendCaps {
        self.caps
    }

    fn execute(
        &mut self,
        graph: &ModelGraph,
        plan: &MemoryPlan,
        inputs: &GraphInputs,
    ) -> Result<GraphOutputs> {
        graph.validate()?;
        plan.verify_no_overlap()?;
        let shaders = self.compile_graph_shaders(graph)?;

        match self.mode {
            VulkanExecutionMode::SoftwareValidation => {
                let mut ref_exec = ReferenceCpuBackend::with_caps(self.caps);
                ref_exec.execute(graph, plan, inputs)
            }
            VulkanExecutionMode::HardwareOnly => {
                let Some(dev) = self.active_device() else {
                    bail!(
                        "VulkanGraphBackend: no Vulkan ICD physical device detected on {}/{} \
                         (probed: {:?}); install a Vulkan 1.3 driver (Mesa ANV/RADV, NVIDIA, or \
                         MoltenVK) or use VulkanGraphBackend::new_software_validation() for CI",
                        std::env::consts::OS,
                        std::env::consts::ARCH,
                        vulkan_icd_candidates()
                    );
                };
                let uncompiled: Vec<&str> = shaders
                    .iter()
                    .filter(|s| s.spirv_bytes.is_none())
                    .map(|s| s.name.as_str())
                    .collect();
                if !uncompiled.is_empty() {
                    bail!(
                        "VulkanGraphBackend: detected {} ({}, Vulkan {}), generated {} GLSL 4.60 \
                         shader(s) into {}, but no SPIR-V compiler (`glslangValidator` or `glslc`) \
                         is on PATH to compile: {:?}",
                        dev.device_name,
                        dev.vendor,
                        dev.api_version,
                        shaders.len(),
                        self.cache_dir.display(),
                        uncompiled
                    );
                }
                bail!(
                    "VulkanGraphBackend: detected {} ({}, Vulkan {}, coopmat={}) and compiled {} \
                     SPIR-V shader(s); Vulkan command-buffer dispatch is not yet wired — use \
                     VulkanGraphBackend::new_software_validation() for functional parity testing",
                    dev.device_name,
                    dev.vendor,
                    dev.api_version,
                    dev.supports_cooperative_matrix,
                    shaders.len()
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::{collections::HashMap, fs};

    use siphon::{
        TransformerConfig,
        graph::{
            DEFAULT_BUFFER_ALIGN, DType, GraphBuildOptions, Shape, TensorData,
            build_transformer_graph, optimize_graph, plan_memory,
        },
    };

    use super::*;

    fn tiny_llama_cfg() -> TransformerConfig {
        TransformerConfig {
            model_type: "llama".to_owned(),
            hidden_size: 16,
            num_hidden_layers: 1,
            vocab_size: 32,
            num_attention_heads: 2,
            num_key_value_heads: Some(2),
            head_dim: Some(8),
            intermediate_size: Some(32),
            moe_intermediate_size: None,
            num_experts: None,
            num_experts_per_tok: None,
            max_position_embeddings: 64,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000.0,
            tie_word_embeddings: false,
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end Vulkan shader generation, fusion parity, and HardwareOnly diagnostic test"
    )]
    fn vulkan_backend_compiles_lowered_graph_shaders_and_validates_fusions() {
        let tmp =
            std::env::temp_dir().join(format!("siphon_vulkan_backend_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);

        let raw =
            build_transformer_graph(&tiny_llama_cfg(), &GraphBuildOptions::default()).unwrap();
        let mut backend = VulkanGraphBackend::new_software_validation()
            .with_cache_dir(tmp.clone())
            .with_kernel_config(VulkanKernelConfig {
                use_coopmat: true,
                subgroup_size: 16,
                ..VulkanKernelConfig::default()
            });

        assert_eq!(backend.name(), "vulkan");
        let caps = backend.caps();
        assert!(caps.fused_add_rmsnorm);
        assert!(caps.fused_gate_up_silu);
        assert!(caps.fused_linear_add);

        let report = optimize_graph(&raw, &caps);
        assert!(report.fused_count > 0);

        let shaders = backend.compile_graph_shaders(&report.graph).unwrap();
        let names: Vec<&str> = shaders.iter().map(|s| s.name.as_str()).collect();
        println!("[siphon-vulkan] compiled/generated graph shaders: {names:?}");
        assert!(names.contains(&"rmsnorm"));
        assert!(names.contains(&"fused_add_rmsnorm"));
        assert!(names.contains(&"linear_gemv"));
        assert!(names.contains(&"linear_gemm_coopmat"));
        assert!(names.contains(&"fused_gate_up_silu"));

        // Execute a small fused MLP graph via SoftwareValidation and verify exact parity vs ReferenceCpuBackend.
        let mut g = ModelGraph::new("vulkan_fused_mlp");
        let x = g.add_input("x", DType::F32, Shape::tokens(8));
        let res = g.add_input("res", DType::F32, Shape::tokens(8));
        let wn = g.add_weight("wn", DType::F32, Shape::vector(8), Some("wn".into()));
        let wg = g.add_weight("wg", DType::F32, Shape::matrix(16, 8), Some("wg".into()));
        let wu = g.add_weight("wu", DType::F32, Shape::matrix(16, 8), Some("wu".into()));
        let wd = g.add_weight("wd", DType::F32, Shape::matrix(8, 16), Some("wd".into()));
        let s = g.add_activation("s", DType::F32, Shape::tokens(8));
        let n = g.add_activation("n", DType::F32, Shape::tokens(8));
        let gt = g.add_activation("gt", DType::F32, Shape::tokens(16));
        let up = g.add_activation("up", DType::F32, Shape::tokens(16));
        let act = g.add_activation("act", DType::F32, Shape::tokens(16));
        let out = g.add_activation("out", DType::F32, Shape::tokens(8));
        g.add_node(OpKind::Add, vec![x, res], vec![s], Some(0), "add");
        g.add_node(
            OpKind::RmsNorm {
                eps: 1e-6,
                one_plus_weight: false,
            },
            vec![s, wn],
            vec![n],
            Some(0),
            "norm",
        );
        g.add_node(
            OpKind::Linear {
                in_features: 8,
                out_features: 16,
                weight_dtype: DType::F32,
                has_bias: false,
            },
            vec![n, wg],
            vec![gt],
            Some(0),
            "gate",
        );
        g.add_node(
            OpKind::Linear {
                in_features: 8,
                out_features: 16,
                weight_dtype: DType::F32,
                has_bias: false,
            },
            vec![n, wu],
            vec![up],
            Some(0),
            "up",
        );
        g.add_node(OpKind::SiluMul, vec![gt, up], vec![act], Some(0), "silu");
        g.add_node(
            OpKind::Linear {
                in_features: 16,
                out_features: 8,
                weight_dtype: DType::F32,
                has_bias: false,
            },
            vec![act, wd],
            vec![out],
            Some(0),
            "down",
        );
        g.mark_output(out);

        let opt = optimize_graph(&g, &backend.caps());
        assert_eq!(opt.fused_count, 2); // FusedAddRmsNorm + FusedGateUpSilu
        let plan = plan_memory(&opt.graph, 1, 2, DEFAULT_BUFFER_ALIGN).unwrap();
        let ref_plan = plan_memory(&g, 1, 2, DEFAULT_BUFFER_ALIGN).unwrap();

        let inputs = GraphInputs {
            batch: 1,
            seq_len: 2,
            tensors: HashMap::from([
                (
                    x,
                    TensorData::F32((0..16).map(|i| (i as f32) * 0.1).collect()),
                ),
                (
                    res,
                    TensorData::F32((0..16).map(|i| (i as f32) * -0.05).collect()),
                ),
            ]),
            weights: HashMap::from([
                ("wn".into(), vec![1.0; 8]),
                (
                    "wg".into(),
                    (0..128).map(|i| ((i as f32) * 0.11).sin() * 0.2).collect(),
                ),
                (
                    "wu".into(),
                    (0..128).map(|i| ((i as f32) * 0.17).cos() * 0.2).collect(),
                ),
                (
                    "wd".into(),
                    (0..128).map(|i| ((i as f32) * 0.13).sin() * 0.2).collect(),
                ),
            ]),
        };

        let vk_out = backend.execute(&opt.graph, &plan, &inputs).unwrap();
        let ref_out = ReferenceCpuBackend::new()
            .execute(&g, &ref_plan, &inputs)
            .unwrap();
        let vk_vals = vk_out.tensors[&opt.graph.outputs[0]].as_f32().unwrap();
        let ref_vals = ref_out.tensors[&out].as_f32().unwrap();
        let max_err = vk_vals
            .iter()
            .zip(ref_vals)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_err < 1e-6,
            "Vulkan software validation parity err: {max_err}"
        );

        // HardwareOnly mode cleanly reports informative diagnostic rather than panicking.
        let mut hw_backend = VulkanGraphBackend::new()
            .unwrap()
            .with_cache_dir(tmp.clone());
        let hw_err = hw_backend.execute(&opt.graph, &plan, &inputs).unwrap_err();
        println!("[siphon-vulkan HardwareOnly diagnostic] {hw_err}");
        assert!(hw_err.to_string().contains("VulkanGraphBackend"));

        let _ = fs::remove_dir_all(&tmp);
    }
}
