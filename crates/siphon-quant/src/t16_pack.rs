//! Model-agnostic streaming `T16` / `AbsVQ` / `QTIP` / `NVFP4` MoE checkpoint packer built on
//! [`siphon::WeightNameScheme`], [`QuantPackTarget`], and [`QuantPackRecipe`].
//!
//! New MoE architectures (e.g. Qwen 3 MoE, Mixtral, Mistral 5, Nemotron-H, DeepSeek-V4.1) can be
//! packed without cloning `dsv41_pack`:
//! - Construct a [`GenericWeightSchemeTarget`] directly from any [`siphon::DecoderArchSpec`] /
//!   [`siphon::WeightNameScheme`] (or implement [`QuantPackTarget`] for model-specific sidecars
//!   such as DeepSeek-V4.1 Engram + MTP/DSpark via [`Dsv41PackTarget`]).
//! - Pair it with any [`QuantPackRecipe`] (such as [`UniformT16Recipe`] or
//!   [`crate::dsv41_pack::Dsv41PackRecipe`]).
//! - Call [`pack_moe_checkpoint_with_target`] to stream one layer shard at a time into ready-to-serve
//!   sharded `.safetensors` + `model.safetensors.index.json` + quantization manifest.

use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::Path,
    time::Instant,
};

use anyhow::{Context as _, Result, bail, ensure};
use half::{bf16, f16};
use serde::{Deserialize, Serialize};
use siphon::{DecoderArchSpec, WeightNameScheme};
use siphon_kernels::t16_f32_to_ue4m4;
use siphon_runtime::{
    absvq::MoeMatrixFormat,
    dsv41::{
        Dsv41LinearWeight,
        quant_manifest::{
            DSV41_MANIFEST_FILENAME, DSV41_MANIFEST_FORMAT, Dsv41LayerQuantSpec, T16Codebook,
        },
        weights::quantize_linear_to_nvfp4,
    },
    nvfp4_host::bf16_bits_to_f32,
    t16::{encode_row_t16, quantize_nvfp4_slab_to_t16, t16_chunk_bytes},
};

use crate::{
    dsv41_ldlq_post::{OutputGainMode, postprocess_f32_quantized_slab},
    dsv41_pack::{
        copy_metadata_assets, read_config_layer_count,
        streaming_io::{ShardReaderPool, StreamingShardWriter, StreamingSourceIndex},
    },
};

/// Generic manifest format tag emitted by [`pack_moe_checkpoint_with_target`] when using
/// [`GenericWeightSchemeTarget`].
pub const GENERIC_QUANT_MANIFEST_FORMAT: &str = "siphon-t16-v1";
/// Default manifest filename emitted by [`GenericWeightSchemeTarget`].
pub const GENERIC_QUANT_MANIFEST_FILENAME: &str = "siphon_quant.json";

/// Canonical MoE SwiGLU / ReLU² expert projection role.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum MoeExpertProj {
    /// Gate projection (`w1` / `gate_proj`).
    Gate,
    /// Up projection (`w3` / `up_proj`).
    Up,
    /// Down projection (`w2` / `down_proj`).
    Down,
}

impl MoeExpertProj {
    /// All three canonical SwiGLU expert projections in standard packing order.
    pub const ALL_SWIGLU: [Self; 3] = [Self::Gate, Self::Up, Self::Down];

    /// DeepSeek / Mistral short projection identifier (`"w1"`, `"w3"`, `"w2"`).
    #[must_use]
    pub const fn as_w123_str(self) -> &'static str {
        match self {
            Self::Gate => "w1",
            Self::Up => "w3",
            Self::Down => "w2",
        }
    }

    /// Standard Hugging Face projection identifier (`"gate_proj"`, `"up_proj"`, `"down_proj"`).
    #[must_use]
    pub const fn as_hf_str(self) -> &'static str {
        match self {
            Self::Gate => "gate_proj",
            Self::Up => "up_proj",
            Self::Down => "down_proj",
        }
    }

    /// Parses either `w1/w3/w2` or `gate_proj/up_proj/down_proj`.
    #[must_use]
    pub fn parse_any(s: &str) -> Option<Self> {
        match s {
            "w1" | "gate_proj" => Some(Self::Gate),
            "w3" | "up_proj" => Some(Self::Up),
            "w2" | "down_proj" => Some(Self::Down),
            _ => None,
        }
    }
}

/// Classification of a single tensor key in a source checkpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TensorRole {
    /// Token embedding table and special embedding markers.
    Embed,
    /// Vision tower / multimodal aligner tensor.
    Vision,
    /// Final norm and output `lm_head` tensor.
    Head,
    /// Non-expert dense tensor belonging to decoder layer `layer_idx`.
    LayerDense {
        layer_idx: usize,
        dense_nvfp4_candidate: bool,
    },
    /// Routed MoE expert tensor belonging to decoder layer `layer_idx`, expert `expert_idx`.
    LayerRoutedExpert {
        layer_idx: usize,
        expert_idx: usize,
        proj: MoeExpertProj,
        suffix: String,
    },
    /// Model-specific per-layer sidecar (e.g., DeepSeek-V4.1 `engram.*` shard).
    LayerSidecar {
        layer_idx: usize,
        kind: &'static str,
    },
    /// Auxiliary predictor / MTP layer tensor (e.g., `mtp.{idx}.*`).
    AuxLayer {
        group: &'static str,
        idx: usize,
        expert: Option<(usize, MoeExpertProj, String)>,
    },
    /// Any other top-level metadata or untagged tensor (preserved verbatim).
    Other,
}

/// Per-layer quantization plan produced by a [`QuantPackRecipe`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayerQuantPlan {
    /// Target format for `Gate` (`w1` / `gate_proj`).
    pub gate: MoeMatrixFormat,
    /// Target format for `Up` (`w3` / `up_proj`).
    pub up: MoeMatrixFormat,
    /// Target format for `Down` (`w2` / `down_proj`).
    pub down: MoeMatrixFormat,
    /// Log2 scale group size (`8` = g256, `4` = block-16 NVFP4).
    pub group_shift: u32,
    /// `T16` trellis codebook variant when any projection uses `T16`.
    pub t16_codebook: T16Codebook,
    /// Emit 1-byte `UE4M4` (`U8`) `T16` chunk scales instead of `F16`.
    pub ue4m4_scales: bool,
    /// Quantize eligible dense projections in this layer to native ModelOpt `NVFP4`.
    pub quantize_dense_nvfp4: bool,
}

impl LayerQuantPlan {
    /// Target format for `proj`.
    #[must_use]
    pub const fn format_for(self, proj: MoeExpertProj) -> MoeMatrixFormat {
        match proj {
            MoeExpertProj::Gate => self.gate,
            MoeExpertProj::Up => self.up,
            MoeExpertProj::Down => self.down,
        }
    }

    /// Whether any routed projection in this layer uses `T16`.
    #[must_use]
    pub const fn uses_t16(self) -> bool {
        self.gate.is_t16() || self.up.is_t16() || self.down.is_t16()
    }

    /// Converts this plan into a serializable [`Dsv41LayerQuantSpec`].
    #[must_use]
    pub const fn to_layer_spec(self) -> Dsv41LayerQuantSpec {
        Dsv41LayerQuantSpec {
            w1: self.gate,
            w3: self.up,
            w2: self.down,
            group_shift: self.group_shift,
            t16_codebook: if self.uses_t16() && !matches!(self.t16_codebook, T16Codebook::BatesS10)
            {
                Some(self.t16_codebook)
            } else {
                None
            },
        }
    }
}

/// Model-agnostic quantization recipe interface for streaming MoE checkpoint packing.
pub trait QuantPackRecipe {
    /// Canonical recipe name written to the quantization manifest.
    fn recipe_name(&self) -> &str;

    /// Default log2 scale group size (`8` for g256 `T16`/`AbsVQ`/`QTIP`, `4` for `NVFP4`).
    fn group_shift(&self) -> u32;

    /// Returns the quantization plan for decoder layer `layer_idx` in a `num_layers`-layer model.
    fn layer_plan(&self, layer_idx: usize, num_layers: usize) -> LayerQuantPlan;

    /// Default `T16` trellis codebook variant for this recipe.
    fn default_t16_codebook(&self) -> T16Codebook {
        T16Codebook::BatesS10
    }

    /// Whether this recipe defaults to 1-byte `UE4M4` `T16` chunk scales.
    fn default_ue4m4_scales(&self) -> bool {
        false
    }

    /// Whether this recipe defaults to rowwise `INT8` embeddings.
    fn default_int8_embed(&self) -> bool {
        false
    }
}

/// Model-agnostic target descriptor describing tensor naming, layer structure, and manifest layout
/// for any MoE architecture backed by [`WeightNameScheme`].
pub trait QuantPackTarget {
    /// Short human-readable architecture / target identifier (e.g. `"deepseek_v41"`, `"qwen3_moe"`).
    fn target_name(&self) -> &str;

    /// Canonical [`WeightNameScheme`] for this architecture.
    fn weight_scheme(&self) -> &WeightNameScheme;

    /// Classifies a tensor key from `model.safetensors.index.json` / `.safetensors` header.
    fn classify_tensor(&self, name: &str) -> TensorRole;

    /// Prefix used when emitting contiguous packed routed-expert slabs for `layer_idx`
    /// (e.g. `"layers.0.ffn"` -> `"layers.0.ffn.experts.w1.{weight,scale}"`).
    fn packed_expert_prefix(&self, layer_idx: usize) -> String;

    /// Projection stem emitted inside packed expert slabs (`"w1"/"w3"/"w2"` or
    /// `"gate_proj"/"up_proj"/"down_proj"`).
    fn proj_tensor_name(&self, proj: MoeExpertProj) -> &'static str;

    /// Whether a dense layer weight tensor key is eligible for native ModelOpt `NVFP4` packing.
    fn is_dense_nvfp4_target(&self, name: &str) -> bool;

    /// Quantization manifest filename written to `dst_dir`.
    fn manifest_filename(&self) -> &'static str {
        GENERIC_QUANT_MANIFEST_FILENAME
    }

    /// Quantization manifest format version tag.
    fn manifest_format(&self) -> &'static str {
        GENERIC_QUANT_MANIFEST_FORMAT
    }
}

// ---------------------------------------------------------------------------
// Generic WeightNameScheme-Driven Pack Target (Qwen 3 MoE, Mixtral, Nemotron-H, Mistral 5, ...)
// ---------------------------------------------------------------------------

/// Model-agnostic [`QuantPackTarget`] derived directly from any [`WeightNameScheme`] /
/// [`DecoderArchSpec`].
#[derive(Debug, Clone)]
pub struct GenericWeightSchemeTarget {
    arch_name: String,
    scheme: WeightNameScheme,
    layer_prefix: String,
    expert_subpath_prefix: String,
    packed_ffn_subpath: String,
    use_w123_names: bool,
    embed_weight: String,
    lm_head_weight: String,
    final_norm_weight: String,
    engram_subpath: Option<String>,
    mtp_prefix: Option<String>,
}

impl GenericWeightSchemeTarget {
    /// Builds a [`GenericWeightSchemeTarget`] directly from a parsed [`DecoderArchSpec`].
    #[must_use]
    pub fn from_arch(spec: &DecoderArchSpec) -> Self {
        let scheme = WeightNameScheme::for_arch(spec);
        Self::from_scheme(spec.arch_name.clone(), scheme)
    }

    /// Builds a [`GenericWeightSchemeTarget`] from an explicit architecture name and
    /// [`WeightNameScheme`].
    #[must_use]
    pub fn from_scheme(arch_name: impl Into<String>, scheme: WeightNameScheme) -> Self {
        let pfx = &scheme.prefix;
        let layer_prefix = format!("{pfx}layers.");
        let embed_weight = format!("{}.weight", scheme.embed.replace("{prefix}", pfx));
        let lm_head_weight = format!("{}.weight", scheme.lm_head.replace("{prefix}", pfx));
        let final_norm_weight = scheme.final_norm.replace("{prefix}", pfx);

        let expert_tpl = scheme
            .experts
            .as_deref()
            .unwrap_or("{prefix}layers.{layer}.mlp.experts.{expert}")
            .replace("{prefix}", pfx);
        // Extract the part between `{layer}.` and `{expert}` (e.g. `"mlp.experts."` or `"ffn.experts."`).
        let expert_subpath_prefix = expert_tpl
            .split_once("{layer}.")
            .map_or("mlp.experts.", |(_, rest)| rest)
            .strip_suffix("{expert}")
            .unwrap_or("mlp.experts.")
            .to_owned();
        let packed_ffn_subpath = expert_subpath_prefix
            .trim_end_matches('.')
            .strip_suffix(".experts")
            .unwrap_or("mlp")
            .to_owned();

        let use_w123_names = scheme.gate_proj.rsplit('.').next() == Some("w1")
            || scheme.down_proj.rsplit('.').next() == Some("w2")
            || scheme.up_proj.rsplit('.').next() == Some("w3");

        let engram_subpath = scheme.engram.as_deref().and_then(|tpl| {
            let expanded = tpl.replace("{prefix}", pfx);
            expanded
                .split_once("{layer}.")
                .map(|(_, sub)| format!("{sub}."))
        });
        let mtp_prefix = scheme.mtp.as_deref().map(|tpl| {
            let expanded = tpl.replace("{prefix}", pfx);
            expanded
                .strip_suffix("{layer}")
                .unwrap_or("mtp.")
                .to_owned()
        });

        Self {
            arch_name: arch_name.into(),
            scheme,
            layer_prefix,
            expert_subpath_prefix,
            packed_ffn_subpath,
            use_w123_names,
            embed_weight,
            lm_head_weight,
            final_norm_weight,
            engram_subpath,
            mtp_prefix,
        }
    }

    fn parse_indexed_prefix<'a>(name: &'a str, prefix: &str) -> Option<(usize, &'a str)> {
        let rest = name.strip_prefix(prefix)?;
        let dot = rest.find('.')?;
        let idx: usize = rest[..dot].parse().ok()?;
        Some((idx, &rest[dot + 1..]))
    }

    fn parse_expert_subpath<'a>(
        &self,
        subpath: &'a str,
    ) -> Option<(usize, MoeExpertProj, &'a str)> {
        let rest = subpath.strip_prefix(&self.expert_subpath_prefix)?;
        let dot1 = rest.find('.')?;
        let expert_idx: usize = rest[..dot1].parse().ok()?;
        let after_e = &rest[dot1 + 1..];
        let dot2 = after_e.find('.')?;
        let proj = MoeExpertProj::parse_any(&after_e[..dot2])?;
        Some((expert_idx, proj, &after_e[dot2 + 1..]))
    }
}

impl QuantPackTarget for GenericWeightSchemeTarget {
    fn target_name(&self) -> &str {
        &self.arch_name
    }

    fn weight_scheme(&self) -> &WeightNameScheme {
        &self.scheme
    }

    fn classify_tensor(&self, name: &str) -> TensorRole {
        if name == self.embed_weight
            || name == "image_start"
            || name == "image_end"
            || name == "image_newline"
        {
            return TensorRole::Embed;
        }
        if name.starts_with("vision.")
            || name.starts_with("aligner.")
            || name.starts_with("visual.")
        {
            return TensorRole::Vision;
        }
        if name == self.lm_head_weight || name == self.final_norm_weight {
            return TensorRole::Head;
        }
        if let Some(ref mtp_pfx) = self.mtp_prefix
            && let Some((idx, sub)) = Self::parse_indexed_prefix(name, mtp_pfx)
        {
            let expert = self
                .parse_expert_subpath(sub)
                .map(|(e, p, s)| (e, p, s.to_owned()));
            return TensorRole::AuxLayer {
                group: "mtp",
                idx,
                expert,
            };
        }
        if let Some((layer_idx, sub)) = Self::parse_indexed_prefix(name, &self.layer_prefix) {
            if let Some(ref eng_sub) = self.engram_subpath
                && sub.starts_with(eng_sub.as_str())
            {
                return TensorRole::LayerSidecar {
                    layer_idx,
                    kind: "engram",
                };
            }
            if let Some((expert_idx, proj, suf)) = self.parse_expert_subpath(sub) {
                return TensorRole::LayerRoutedExpert {
                    layer_idx,
                    expert_idx,
                    proj,
                    suffix: suf.to_owned(),
                };
            }
            return TensorRole::LayerDense {
                layer_idx,
                dense_nvfp4_candidate: self.is_dense_nvfp4_target(name),
            };
        }
        TensorRole::Other
    }

    fn packed_expert_prefix(&self, layer_idx: usize) -> String {
        format!(
            "{}{layer_idx}.{}",
            self.layer_prefix, self.packed_ffn_subpath
        )
    }

    fn proj_tensor_name(&self, proj: MoeExpertProj) -> &'static str {
        if self.use_w123_names {
            proj.as_w123_str()
        } else {
            proj.as_hf_str()
        }
    }

    fn is_dense_nvfp4_target(&self, name: &str) -> bool {
        name.ends_with(".q_proj.weight")
            || name.ends_with(".k_proj.weight")
            || name.ends_with(".v_proj.weight")
            || name.ends_with(".o_proj.weight")
            || name.ends_with(".shared_experts.gate_proj.weight")
            || name.ends_with(".shared_experts.up_proj.weight")
            || name.ends_with(".shared_experts.down_proj.weight")
            || name.ends_with(".shared_experts.w1.weight")
            || name.ends_with(".shared_experts.w2.weight")
            || name.ends_with(".shared_experts.w3.weight")
    }
}

// ---------------------------------------------------------------------------
// DeepSeek-V4.1 Pack Target (Implemented Directly on Top of GenericWeightSchemeTarget)
// ---------------------------------------------------------------------------

/// DeepSeek-V4.1 [`QuantPackTarget`] backed by [`WeightNameScheme::deepseek_v41`].
#[derive(Debug, Clone)]
pub struct Dsv41PackTarget {
    inner: GenericWeightSchemeTarget,
}

impl Default for Dsv41PackTarget {
    fn default() -> Self {
        Self::new()
    }
}

impl Dsv41PackTarget {
    /// Creates the canonical DeepSeek-V4.1 pack target (`layers.{L}.ffn.experts.{E}.w{1,2,3}.*`,
    /// `engram.*`, `mtp.*`, `dsv41_quant.json`).
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: GenericWeightSchemeTarget::from_scheme(
                "deepseek_v41",
                WeightNameScheme::deepseek_v41(),
            ),
        }
    }
}

impl QuantPackTarget for Dsv41PackTarget {
    fn target_name(&self) -> &str {
        self.inner.target_name()
    }

    fn weight_scheme(&self) -> &WeightNameScheme {
        self.inner.weight_scheme()
    }

    fn classify_tensor(&self, name: &str) -> TensorRole {
        match self.inner.classify_tensor(name) {
            TensorRole::LayerDense { layer_idx, .. } => TensorRole::LayerDense {
                layer_idx,
                dense_nvfp4_candidate: self.is_dense_nvfp4_target(name),
            },
            other => other,
        }
    }

    fn packed_expert_prefix(&self, layer_idx: usize) -> String {
        self.inner.packed_expert_prefix(layer_idx)
    }

    fn proj_tensor_name(&self, proj: MoeExpertProj) -> &'static str {
        proj.as_w123_str()
    }

    fn is_dense_nvfp4_target(&self, name: &str) -> bool {
        name.ends_with(".attn.wq_b.weight")
            || name.ends_with(".attn.wo_a.weight")
            || name.ends_with(".attn.wo_b.weight")
            || name.ends_with(".ffn.shared_experts.w1.weight")
            || name.ends_with(".ffn.shared_experts.w2.weight")
            || name.ends_with(".ffn.shared_experts.w3.weight")
    }

    fn manifest_filename(&self) -> &'static str {
        DSV41_MANIFEST_FILENAME
    }

    fn manifest_format(&self) -> &'static str {
        DSV41_MANIFEST_FORMAT
    }
}

// ---------------------------------------------------------------------------
// Generic Uniform / Asymmetric T16 Recipe
// ---------------------------------------------------------------------------

/// Model-agnostic `T16` quantization recipe supporting uniform or asymmetric `(gate/up, down)`
/// bit-widths, `S=10` / `S=12` codebooks, 1-byte `UE4M4` scales, and optional `INT8` embeddings.
#[derive(Debug, Clone)]
pub struct UniformT16Recipe {
    /// Canonical recipe identifier recorded in the quantization manifest.
    pub name: String,
    /// `T16` format for `Gate` (`w1` / `gate_proj`) and `Up` (`w3` / `up_proj`).
    pub gate_up_fmt: MoeMatrixFormat,
    /// `T16` format for `Down` (`w2` / `down_proj`).
    pub down_fmt: MoeMatrixFormat,
    /// `T16` trellis codebook variant (`BatesS10`, `GaussS10`, `GaussS12`).
    pub codebook: T16Codebook,
    /// Emit 1-byte `UE4M4` (`U8`) `T16` chunk scales instead of `F16`.
    pub ue4m4_scales: bool,
    /// Quantize eligible dense projections to native ModelOpt `NVFP4`.
    pub dense_nvfp4: bool,
    /// Quantize `embed.weight` from `BF16` to rowwise symmetric `INT8`.
    pub int8_embed: bool,
}

impl UniformT16Recipe {
    /// Creates a uniform `T16` recipe at `k_bits` (`2..=8`) with `codebook`.
    pub fn uniform_t16(k_bits: u32, codebook: T16Codebook) -> Result<Self> {
        let fmt = t16_format_for_k(k_bits)?;
        Ok(Self {
            name: format!("t16-k{k_bits}-{}", codebook.as_str()),
            gate_up_fmt: fmt,
            down_fmt: fmt,
            codebook,
            ue4m4_scales: codebook == T16Codebook::GaussS12,
            dense_nvfp4: false,
            int8_embed: false,
        })
    }

    /// Creates an asymmetric `T16` recipe protecting `down_proj` / `w2` at `down_k` while packing
    /// `gate_proj` / `up_proj` (`w1` / `w3`) at `gate_up_k`.
    pub fn asymmetric_t16(gate_up_k: u32, down_k: u32, codebook: T16Codebook) -> Result<Self> {
        let gate_up_fmt = t16_format_for_k(gate_up_k)?;
        let down_fmt = t16_format_for_k(down_k)?;
        Ok(Self {
            name: format!("t16-k{gate_up_k}-w2k{down_k}-{}", codebook.as_str()),
            gate_up_fmt,
            down_fmt,
            codebook,
            ue4m4_scales: codebook == T16Codebook::GaussS12,
            dense_nvfp4: false,
            int8_embed: false,
        })
    }
}

impl QuantPackRecipe for UniformT16Recipe {
    fn recipe_name(&self) -> &str {
        &self.name
    }

    fn group_shift(&self) -> u32 {
        8
    }

    fn layer_plan(&self, _layer_idx: usize, _num_layers: usize) -> LayerQuantPlan {
        LayerQuantPlan {
            gate: self.gate_up_fmt,
            up: self.gate_up_fmt,
            down: self.down_fmt,
            group_shift: 8,
            t16_codebook: self.codebook,
            ue4m4_scales: self.ue4m4_scales,
            quantize_dense_nvfp4: self.dense_nvfp4,
        }
    }

    fn default_t16_codebook(&self) -> T16Codebook {
        self.codebook
    }

    fn default_ue4m4_scales(&self) -> bool {
        self.ue4m4_scales
    }

    fn default_int8_embed(&self) -> bool {
        self.int8_embed
    }
}

/// Maps `k_bits` in `2..=8` to the corresponding [`MoeMatrixFormat::T16K*`] variant.
pub fn t16_format_for_k(k_bits: u32) -> Result<MoeMatrixFormat> {
    match k_bits {
        2 => Ok(MoeMatrixFormat::T16K2),
        3 => Ok(MoeMatrixFormat::T16K3),
        4 => Ok(MoeMatrixFormat::T16K4),
        5 => Ok(MoeMatrixFormat::T16K5),
        6 => Ok(MoeMatrixFormat::T16K6),
        7 => Ok(MoeMatrixFormat::T16K7),
        8 => Ok(MoeMatrixFormat::T16K8),
        other => bail!("invalid T16 bit-width K={other} (expected 2..=8)"),
    }
}

// ---------------------------------------------------------------------------
// Shared Low-Level Encoding Helpers (UE4M4 Scales, INT8 Embed, Generic T16 Slab)
// ---------------------------------------------------------------------------

/// Converts little-endian `F16` chunk scales (`[n_scales * 2]` bytes) into 1-byte `UE4M4` (`U8`)
/// chunk scales (`[n_scales]` bytes).
#[must_use]
pub fn convert_f16_scales_to_ue4m4(raw_f16: &[u8]) -> Vec<u8> {
    raw_f16
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| t16_f32_to_ue4m4(f16::from_bits(u16::from_le_bytes(*c)).to_f32()))
        .collect()
}

/// Quantizes a `BF16` embedding weight `[rows, cols]` into per-row symmetric `I8` weights + `F32`
/// row scales, returning `(weight_i8_bytes, scale_f32_bytes)`.
pub fn quantize_bf16_embed_to_int8(
    raw_bf16: &[u8],
    rows: usize,
    cols: usize,
) -> Result<(Vec<u8>, Vec<u8>)> {
    ensure!(
        raw_bf16.len() == rows * cols * 2,
        "embed weight byte len {} != {}*{}*2",
        raw_bf16.len(),
        rows,
        cols
    );
    let mut q_bytes = vec![0u8; rows * cols];
    let mut scales = vec![0.0f32; rows];
    for (r, sc_slot) in scales.iter_mut().enumerate().take(rows) {
        let base = r * cols * 2;
        let mut amax = 0.0f32;
        for c in 0..cols {
            let bits = u16::from_le_bytes([raw_bf16[base + c * 2], raw_bf16[base + c * 2 + 1]]);
            let v = bf16::from_bits(bits).to_f32().abs();
            if v > amax {
                amax = v;
            }
        }
        let sc = if amax > 0.0 { amax / 127.0 } else { 1.0 };
        let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
        *sc_slot = sc;
        let q_base = r * cols;
        for c in 0..cols {
            let bits = u16::from_le_bytes([raw_bf16[base + c * 2], raw_bf16[base + c * 2 + 1]]);
            let v = bf16::from_bits(bits).to_f32();
            let q = (v * inv).round().clamp(-127.0, 127.0) as i8;
            q_bytes[q_base + c] = q.cast_unsigned();
        }
    }
    let mut sc_bytes = Vec::with_capacity(rows * 4);
    for s in scales {
        sc_bytes.extend_from_slice(&s.to_le_bytes());
    }
    Ok((q_bytes, sc_bytes))
}

/// Encodes a row-major `f32` routed-expert slab (`[n_rows, in_dim]`, `in_dim % 256 == 0`) into
/// contiguous `T16` (`K=2..=8`, `g256`), optionally applying data-free variance-preserving output
/// gain correction and/or 1-byte `UE4M4` scale conversion.
///
/// Returns `(codes_bytes, scales_bytes, scale_dtype)` where `scale_dtype` is `"U8"` (`UE4M4`) or
/// `"F16"`.
pub fn encode_f32_expert_slab_to_t16(
    rows_f32: &[f32],
    n_rows: usize,
    in_dim: usize,
    fmt: MoeMatrixFormat,
    ue4m4_scales: bool,
    output_gain: OutputGainMode,
) -> Result<(Vec<u8>, Vec<u8>, &'static str)> {
    let k_bits = fmt
        .t16_k_bits()
        .ok_or_else(|| anyhow::anyhow!("format {fmt:?} is not a T16 format"))?;
    ensure!(
        in_dim.is_multiple_of(256),
        "T16 packing requires in_dim ({in_dim}) to be a multiple of 256"
    );
    ensure!(
        rows_f32.len() == n_rows * in_dim,
        "f32 slab len {} != {}*{}",
        rows_f32.len(),
        n_rows,
        in_dim
    );
    let n_chunks = in_dim / 256;
    let ch_bytes = t16_chunk_bytes(k_bits);
    let row_code_bytes = n_chunks * ch_bytes;
    let mut codes = vec![0u8; n_rows * row_code_bytes];
    let mut scales_f16 = vec![0u8; n_rows * n_chunks * 2];

    let n_threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(n_rows.max(1));
    let chunk_rows = n_rows.div_ceil(n_threads);

    std::thread::scope(|scope| {
        let mut c_rem = codes.as_mut_slice();
        let mut s_rem = scales_f16.as_mut_slice();
        let mut r0 = 0usize;
        while r0 < n_rows {
            let take = chunk_rows.min(n_rows - r0);
            let src_slice = &rows_f32[r0 * in_dim..(r0 + take) * in_dim];
            let (c_part, c_next) = c_rem.split_at_mut(take * row_code_bytes);
            let (s_part, s_next) = s_rem.split_at_mut(take * n_chunks * 2);
            c_rem = c_next;
            s_rem = s_next;
            r0 += take;
            scope.spawn(move || {
                let mut row_scales = vec![f16::ZERO; n_chunks];
                for r in 0..take {
                    encode_row_t16(
                        k_bits,
                        &src_slice[r * in_dim..(r + 1) * in_dim],
                        8,
                        &mut c_part[r * row_code_bytes..(r + 1) * row_code_bytes],
                        &mut row_scales,
                    );
                    let dst_s = &mut s_part[r * n_chunks * 2..(r + 1) * n_chunks * 2];
                    for (ci, sc) in row_scales.iter().enumerate() {
                        dst_s[ci * 2..ci * 2 + 2].copy_from_slice(&sc.to_le_bytes());
                    }
                }
            });
        }
    });

    if output_gain != OutputGainMode::Off {
        let post_cfg = crate::dsv41_ldlq::Dsv41LdlqConfig::disabled().with_output_gain(output_gain);
        postprocess_f32_quantized_slab(
            fmt,
            rows_f32,
            1,
            n_rows,
            in_dim,
            8,
            &codes,
            &mut scales_f16,
            None,
            None,
            &post_cfg,
        )?;
    }

    if ue4m4_scales {
        Ok((codes, convert_f16_scales_to_ue4m4(&scales_f16), "U8"))
    } else {
        Ok((codes, scales_f16, "F16"))
    }
}

// ---------------------------------------------------------------------------
// Generic Streaming MoE T16 Checkpoint Packer
// ---------------------------------------------------------------------------

/// Options for [`pack_moe_checkpoint_with_target`].
#[derive(Debug, Clone)]
pub struct GenericT16PackOptions {
    /// Optional pipeline-parallel stage range `[start_layer, end_layer)`.
    pub stage: Option<(usize, usize)>,
    /// Output-gain correction folded into chunk scales (`DataFreeVar` recommended for `T16`).
    pub output_gain: OutputGainMode,
    /// Optional override for `T16` codebook (defaults to recipe's `default_t16_codebook()`).
    pub t16_codebook: Option<T16Codebook>,
    /// Optional override for 1-byte `UE4M4` scales (defaults to recipe's `default_ue4m4_scales()`).
    pub ue4m4_scales: Option<bool>,
    /// Optional override for `INT8` embedding quantization.
    pub int8_embed: Option<bool>,
}

impl Default for GenericT16PackOptions {
    fn default() -> Self {
        Self {
            stage: None,
            output_gain: OutputGainMode::DataFreeVar,
            t16_codebook: None,
            ue4m4_scales: None,
            int8_embed: None,
        }
    }
}

/// Model-agnostic quantization manifest emitted by [`pack_moe_checkpoint_with_target`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GenericQuantManifest {
    /// Manifest format tag (e.g. `"siphon-t16-v1"` or `"siphon-dsv41-v1"`).
    pub format: String,
    /// Architecture target name (e.g. `"qwen3_moe"`, `"mixtral"`, `"deepseek_v41"`).
    pub target: String,
    /// Recipe identifier.
    pub recipe: String,
    /// Default log2 scale group size (`8` = g256).
    pub moe_group_shift: u32,
    /// Whether routed experts are stored as contiguous per-layer slabs.
    pub contiguous_moe_slabs: bool,
    /// Total decoder layers in the full checkpoint.
    pub num_hidden_layers: usize,
    /// Optional stage range `[start, end)`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stage: Option<(usize, usize)>,
    /// Per-layer MoE quantization descriptors.
    pub layers: BTreeMap<usize, Dsv41LayerQuantSpec>,
    /// `T16` trellis state bit-width (`10` or `12`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub t16_state_bits: Option<u32>,
    /// `T16` LCG multiplier (`"0x9597"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub t16_mul: Option<String>,
    /// `T16` codebook variant (`"bates-s10"`, `"gauss-s10"`, `"gauss-s12"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub t16_codebook: Option<T16Codebook>,
    /// Output-gain correction applied during packing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_gain_correction: Option<String>,
}

/// Summary returned by [`pack_moe_checkpoint_with_target`].
#[derive(Debug, Clone)]
pub struct GenericT16PackSummary {
    pub target: String,
    pub recipe: String,
    pub num_shards: usize,
    pub num_tensors: usize,
    pub total_written_bytes: u64,
    pub num_packed_layers: usize,
    pub elapsed_secs: f64,
}

fn decode_float_tensor_to_f32(dtype: &str, bytes: &[u8]) -> Result<Vec<f32>> {
    match dtype {
        "F32" => Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()),
        "BF16" => Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| bf16_bits_to_f32(u16::from_le_bytes(*c)))
            .collect()),
        "F16" => Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f16::from_bits(u16::from_le_bytes(*c)).to_f32())
            .collect()),
        other => bail!("unsupported floating-point expert dtype `{other}` for generic T16 packer"),
    }
}

/// Streams any MoE checkpoint matching `target` (`WeightNameScheme`-driven) through `recipe`,
/// packing BF16/F16/F32 or NVFP4 per-expert weights into contiguous `T16` per-layer slabs and
/// writing sharded `.safetensors`, `model.safetensors.index.json`, and the quantization manifest.
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end streaming MoE checkpoint classification, per-layer T16 packing, dense NVFP4 packing, and manifest emission"
)]
pub fn pack_moe_checkpoint_with_target<T: QuantPackTarget, R: QuantPackRecipe>(
    target: &T,
    recipe: &R,
    src_dir: &Path,
    dst_dir: &Path,
    opts: &GenericT16PackOptions,
) -> Result<GenericT16PackSummary> {
    let t0 = Instant::now();
    let src_index = StreamingSourceIndex::open(src_dir)?;

    let mut embed_keys = Vec::new();
    let mut vision_keys = Vec::new();
    let mut head_keys = Vec::new();
    let mut other_keys = Vec::new();
    let mut layer_dense: BTreeMap<usize, Vec<String>> = BTreeMap::new();
    let mut layer_experts: BTreeMap<usize, BTreeMap<(usize, MoeExpertProj, String), String>> =
        BTreeMap::new();
    let mut max_layer: Option<usize> = None;

    for name in src_index.tensors.keys() {
        match target.classify_tensor(name) {
            TensorRole::Embed => embed_keys.push(name.clone()),
            TensorRole::Vision => vision_keys.push(name.clone()),
            TensorRole::Head => head_keys.push(name.clone()),
            TensorRole::LayerDense { layer_idx, .. } => {
                max_layer = Some(max_layer.map_or(layer_idx, |m| m.max(layer_idx)));
                layer_dense.entry(layer_idx).or_default().push(name.clone());
            }
            TensorRole::LayerRoutedExpert {
                layer_idx,
                expert_idx,
                proj,
                suffix,
            } => {
                max_layer = Some(max_layer.map_or(layer_idx, |m| m.max(layer_idx)));
                layer_experts
                    .entry(layer_idx)
                    .or_default()
                    .insert((expert_idx, proj, suffix), name.clone());
            }
            TensorRole::LayerSidecar { layer_idx, .. } => {
                max_layer = Some(max_layer.map_or(layer_idx, |m| m.max(layer_idx)));
                layer_dense.entry(layer_idx).or_default().push(name.clone());
            }
            TensorRole::AuxLayer { .. } | TensorRole::Other => other_keys.push(name.clone()),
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

    let effective_cb = opts
        .t16_codebook
        .unwrap_or_else(|| recipe.default_t16_codebook());
    let effective_ue4m4 = opts
        .ue4m4_scales
        .unwrap_or_else(|| recipe.default_ue4m4_scales());
    let effective_int8_embed = opts
        .int8_embed
        .unwrap_or_else(|| recipe.default_int8_embed());

    let mut writer = StreamingShardWriter::new(dst_dir)?;
    let mut pool = ShardReaderPool::new();

    if stage_start == 0 {
        for name in &embed_keys {
            let loc = &src_index.tensors[name];
            let data = pool.read_tensor_bytes(loc)?;
            if effective_int8_embed && loc.dtype == "BF16" && loc.shape.len() == 2 {
                let (q_bytes, sc_bytes) =
                    quantize_bf16_embed_to_int8(&data, loc.shape[0], loc.shape[1])?;
                let scale_name = format!("{}.scale", name.trim_end_matches(".weight"));
                writer.push(name.clone(), "I8".to_owned(), loc.shape.clone(), q_bytes);
                writer.push(scale_name, "F32".to_owned(), vec![loc.shape[0]], sc_bytes);
            } else {
                writer.push(name.clone(), loc.dtype.clone(), loc.shape.clone(), data);
            }
        }
        for name in &vision_keys {
            let loc = &src_index.tensors[name];
            let data = pool.read_tensor_bytes(loc)?;
            writer.push(name.clone(), loc.dtype.clone(), loc.shape.clone(), data);
        }
        for name in &other_keys {
            let loc = &src_index.tensors[name];
            let data = pool.read_tensor_bytes(loc)?;
            writer.push(name.clone(), loc.dtype.clone(), loc.shape.clone(), data);
        }
        writer.flush_shard()?;
    }

    let mut manifest_layers = BTreeMap::new();
    for l in stage_start..stage_end {
        let mut plan = recipe.layer_plan(l, num_hidden_layers);
        plan.t16_codebook = effective_cb;
        plan.ue4m4_scales = effective_ue4m4;
        let mut layer_pool = ShardReaderPool::new();

        if let Some(dense_keys) = layer_dense.get(&l) {
            let mut skipped = BTreeSet::new();
            if plan.quantize_dense_nvfp4 {
                for name in dense_keys {
                    if !target.is_dense_nvfp4_target(name) {
                        continue;
                    }
                    let loc = &src_index.tensors[name];
                    if loc.shape.len() != 2 || !loc.shape[1].is_multiple_of(16) {
                        continue;
                    }
                    let raw = layer_pool.read_tensor_bytes(loc)?;
                    let lin = match loc.dtype.as_str() {
                        "BF16" => Dsv41LinearWeight::Bf16 {
                            data: raw
                                .as_chunks::<2>()
                                .0
                                .iter()
                                .map(|c| u16::from_le_bytes(*c))
                                .collect(),
                            out_dim: loc.shape[0],
                            in_dim: loc.shape[1],
                        },
                        "F32" => Dsv41LinearWeight::Fp32 {
                            data: raw
                                .as_chunks::<4>()
                                .0
                                .iter()
                                .map(|c| f32::from_le_bytes(*c))
                                .collect(),
                            out_dim: loc.shape[0],
                            in_dim: loc.shape[1],
                        },
                        _ => continue,
                    };
                    if let Dsv41LinearWeight::Nvfp4 {
                        weight,
                        scale,
                        gs2,
                        out_dim,
                        in_dim,
                    } = quantize_linear_to_nvfp4(&lin)?
                    {
                        let pfx = name.trim_end_matches(".weight");
                        writer.push(
                            format!("{pfx}.weight"),
                            "U8".to_owned(),
                            vec![out_dim, in_dim / 2],
                            weight,
                        );
                        writer.push(
                            format!("{pfx}.weight_scale"),
                            "F8_E4M3".to_owned(),
                            vec![out_dim, in_dim / 16],
                            scale,
                        );
                        writer.push(
                            format!("{pfx}.weight_scale_2"),
                            "F32".to_owned(),
                            vec![1],
                            gs2.to_le_bytes().to_vec(),
                        );
                        skipped.insert(name.clone());
                    }
                }
            }
            for name in dense_keys {
                if skipped.contains(name) {
                    continue;
                }
                let loc = &src_index.tensors[name];
                let data = layer_pool.read_tensor_bytes(loc)?;
                writer.push(name.clone(), loc.dtype.clone(), loc.shape.clone(), data);
            }
        }

        if let Some(exp_map) = layer_experts.get(&l) {
            let n_experts = exp_map
                .keys()
                .map(|(e, _, _)| *e)
                .max()
                .map_or(0, |m| m + 1);
            ensure!(n_experts > 0, "layer {l}: no routed experts found");
            let packed_pfx = target.packed_expert_prefix(l);

            for proj in MoeExpertProj::ALL_SWIGLU {
                let Some(e0_w_key) = exp_map.get(&(0, proj, "weight".to_owned())) else {
                    // Relu2 MoE architectures (e.g. Nemotron-H) omit `gate_proj`.
                    continue;
                };
                let target_fmt = plan.format_for(proj);
                let proj_name = target.proj_tensor_name(proj);
                let e0_loc = &src_index.tensors[e0_w_key];
                ensure!(
                    e0_loc.shape.len() == 2,
                    "layer {l} expert 0 {proj_name} must be 2D, got {:?}",
                    e0_loc.shape
                );

                let is_nvfp4 = e0_loc.dtype == "U8"
                    && exp_map.contains_key(&(0, proj, "weight_scale".to_owned()));

                let (out_dim, in_dim, codes, scales, scale_dtype) =
                    if is_nvfp4 {
                        let out_dim = e0_loc.shape[0];
                        let in_dim = e0_loc.shape[1] * 2;
                        let w_exp_bytes = out_dim * (in_dim / 2);
                        let s_exp_bytes = out_dim * (in_dim / 16);
                        let mut nvfp4_q = vec![0u8; n_experts * w_exp_bytes];
                        let mut nvfp4_s = vec![0u8; n_experts * s_exp_bytes];
                        let mut gs2 = vec![1.0f32; n_experts];
                        for e in 0..n_experts {
                            let wk = exp_map.get(&(e, proj, "weight".to_owned())).with_context(
                                || format!("missing layer {l} expert {e} {proj_name}.weight"),
                            )?;
                            let sk = exp_map
                                .get(&(e, proj, "weight_scale".to_owned()))
                                .with_context(|| {
                                    format!("missing layer {l} expert {e} {proj_name}.weight_scale")
                                })?;
                            layer_pool.read_tensor_into(
                                &src_index.tensors[wk],
                                &mut nvfp4_q[e * w_exp_bytes..(e + 1) * w_exp_bytes],
                            )?;
                            layer_pool.read_tensor_into(
                                &src_index.tensors[sk],
                                &mut nvfp4_s[e * s_exp_bytes..(e + 1) * s_exp_bytes],
                            )?;
                            if let Some(g2k) = exp_map.get(&(e, proj, "weight_scale_2".to_owned()))
                            {
                                let gb = layer_pool.read_tensor_bytes(&src_index.tensors[g2k])?;
                                if gb.len() == 4 {
                                    gs2[e] = f32::from_le_bytes([gb[0], gb[1], gb[2], gb[3]]);
                                }
                            }
                        }
                        let k_bits = target_fmt.t16_k_bits().ok_or_else(|| {
                            anyhow::anyhow!(
                                "generic T16 packer requires T16 format, got {target_fmt:?}"
                            )
                        })?;
                        let (c, s_f16) = quantize_nvfp4_slab_to_t16(
                            k_bits,
                            &nvfp4_q,
                            &nvfp4_s,
                            &gs2,
                            n_experts * out_dim,
                            in_dim,
                            plan.group_shift,
                        );
                        let (s_out, sd) = if plan.ue4m4_scales {
                            (convert_f16_scales_to_ue4m4(&s_f16), "U8")
                        } else {
                            (s_f16, "F16")
                        };
                        (out_dim, in_dim, c, s_out, sd)
                    } else {
                        let out_dim = e0_loc.shape[0];
                        let in_dim = e0_loc.shape[1];
                        let mut all_f32 = Vec::with_capacity(n_experts * out_dim * in_dim);
                        for e in 0..n_experts {
                            let wk = exp_map.get(&(e, proj, "weight".to_owned())).with_context(
                                || format!("missing layer {l} expert {e} {proj_name}.weight"),
                            )?;
                            let loc = &src_index.tensors[wk];
                            let raw = layer_pool.read_tensor_bytes(loc)?;
                            let dec = decode_float_tensor_to_f32(&loc.dtype, &raw)?;
                            ensure!(
                                dec.len() == out_dim * in_dim,
                                "layer {l} expert {e} {proj_name} len {} != {}*{}",
                                dec.len(),
                                out_dim,
                                in_dim
                            );
                            all_f32.extend_from_slice(&dec);
                        }
                        let (c, s, sd) = encode_f32_expert_slab_to_t16(
                            &all_f32,
                            n_experts * out_dim,
                            in_dim,
                            target_fmt,
                            plan.ue4m4_scales,
                            opts.output_gain,
                        )?;
                        (out_dim, in_dim, c, s, sd)
                    };

                let k_bits = target_fmt.t16_k_bits().expect("validated T16 format");
                let row_code_bytes = (in_dim / 256) * t16_chunk_bytes(k_bits);
                let n_chunks = in_dim / 256;
                writer.push(
                    format!("{packed_pfx}.experts.{proj_name}.weight"),
                    "U8".to_owned(),
                    vec![n_experts, out_dim, row_code_bytes],
                    codes,
                );
                writer.push(
                    format!("{packed_pfx}.experts.{proj_name}.scale"),
                    scale_dtype.to_owned(),
                    vec![n_experts, out_dim, n_chunks],
                    scales,
                );
            }

            manifest_layers.insert(l, plan.to_layer_spec());
        }

        writer.flush_shard()?;
    }

    if stage_end == num_hidden_layers && !head_keys.is_empty() {
        for name in &head_keys {
            let loc = &src_index.tensors[name];
            let data = pool.read_tensor_bytes(loc)?;
            writer.push(name.clone(), loc.dtype.clone(), loc.shape.clone(), data);
        }
        writer.flush_shard()?;
    }

    let (num_shards, num_tensors, total_written_bytes) = writer.finish()?;
    let has_t16 = manifest_layers
        .values()
        .any(|s| s.w1.is_t16() || s.w3.is_t16() || s.w2.is_t16());
    let manifest = GenericQuantManifest {
        format: target.manifest_format().to_owned(),
        target: target.target_name().to_owned(),
        recipe: recipe.recipe_name().to_owned(),
        moe_group_shift: recipe.group_shift(),
        contiguous_moe_slabs: true,
        num_hidden_layers,
        stage: opts.stage,
        layers: manifest_layers,
        t16_state_bits: has_t16.then_some(effective_cb.state_bits()),
        t16_mul: has_t16.then(|| "0x9597".to_owned()),
        t16_codebook: has_t16
            .then_some(effective_cb)
            .filter(|&cb| cb != T16Codebook::BatesS10),
        output_gain_correction: (opts.output_gain != OutputGainMode::Off)
            .then(|| opts.output_gain.as_str().to_owned()),
    };
    fs::write(
        dst_dir.join(target.manifest_filename()),
        serde_json::to_string_pretty(&manifest)?,
    )?;
    copy_metadata_assets(src_dir, dst_dir)?;

    Ok(GenericT16PackSummary {
        target: target.target_name().to_owned(),
        recipe: recipe.recipe_name().to_owned(),
        num_shards,
        num_tensors,
        total_written_bytes,
        num_packed_layers: manifest.layers.len(),
        elapsed_secs: t0.elapsed().as_secs_f64(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write as _;

    #[test]
    fn generic_weight_scheme_targets_classify_multiple_moe_architectures() {
        // 1. Qwen 3 MoE (`model.layers.{L}.mlp.experts.{E}.{gate_proj,up_proj,down_proj}.weight`)
        let qwen3 = GenericWeightSchemeTarget::from_scheme("qwen3_moe", WeightNameScheme::qwen3());
        assert_eq!(
            qwen3.classify_tensor("model.embed_tokens.weight"),
            TensorRole::Embed
        );
        assert_eq!(qwen3.classify_tensor("lm_head.weight"), TensorRole::Head);
        assert_eq!(
            qwen3.classify_tensor("model.layers.3.mlp.experts.17.gate_proj.weight"),
            TensorRole::LayerRoutedExpert {
                layer_idx: 3,
                expert_idx: 17,
                proj: MoeExpertProj::Gate,
                suffix: "weight".to_owned(),
            }
        );
        assert_eq!(
            qwen3.classify_tensor("model.layers.3.mlp.experts.17.down_proj.weight"),
            TensorRole::LayerRoutedExpert {
                layer_idx: 3,
                expert_idx: 17,
                proj: MoeExpertProj::Down,
                suffix: "weight".to_owned(),
            }
        );
        assert_eq!(qwen3.packed_expert_prefix(3), "model.layers.3.mlp");
        assert_eq!(qwen3.proj_tensor_name(MoeExpertProj::Gate), "gate_proj");
        assert_eq!(qwen3.proj_tensor_name(MoeExpertProj::Down), "down_proj");

        // 2. DeepSeek-V4.1 (`layers.{L}.ffn.experts.{E}.w{1,2,3}.*` + `engram.*` + `mtp.*`)
        let dsv41 = Dsv41PackTarget::new();
        assert_eq!(dsv41.classify_tensor("embed.weight"), TensorRole::Embed);
        assert_eq!(dsv41.classify_tensor("head.weight"), TensorRole::Head);
        assert_eq!(
            dsv41.classify_tensor("layers.1.engram.table.weight"),
            TensorRole::LayerSidecar {
                layer_idx: 1,
                kind: "engram",
            }
        );
        assert_eq!(
            dsv41.classify_tensor("layers.12.ffn.experts.383.w2.weight_scale"),
            TensorRole::LayerRoutedExpert {
                layer_idx: 12,
                expert_idx: 383,
                proj: MoeExpertProj::Down,
                suffix: "weight_scale".to_owned(),
            }
        );
        assert_eq!(
            dsv41.classify_tensor("mtp.0.ffn.experts.5.w1.weight"),
            TensorRole::AuxLayer {
                group: "mtp",
                idx: 0,
                expert: Some((5, MoeExpertProj::Gate, "weight".to_owned())),
            }
        );
        assert!(dsv41.is_dense_nvfp4_target("layers.4.attn.wq_b.weight"));
        assert!(!dsv41.is_dense_nvfp4_target("layers.4.attn.wq_a.weight"));
        assert_eq!(dsv41.packed_expert_prefix(12), "layers.12.ffn");
        assert_eq!(dsv41.proj_tensor_name(MoeExpertProj::Down), "w2");

        // 3. Nemotron-H (`backbone.layers.{L}.mixer.experts.{E}.{up_proj,down_proj}.weight`)
        let nemotron =
            GenericWeightSchemeTarget::from_scheme("nemotron_h", WeightNameScheme::nemotron_h());
        assert_eq!(
            nemotron.classify_tensor("backbone.embeddings.weight"),
            TensorRole::Embed
        );
        assert_eq!(
            nemotron.classify_tensor("backbone.layers.7.mixer.experts.4.up_proj.weight"),
            TensorRole::LayerRoutedExpert {
                layer_idx: 7,
                expert_idx: 4,
                proj: MoeExpertProj::Up,
                suffix: "weight".to_owned(),
            }
        );
        assert_eq!(nemotron.packed_expert_prefix(7), "backbone.layers.7.mixer");
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "builds a complete synthetic Qwen3-MoE BF16 checkpoint on disk and verifies generic T16 packing, manifest, and tensor shapes"
    )]
    fn generic_t16_packer_packs_synthetic_qwen3_moe_bf16_checkpoint() {
        let src_dir = tempfile::tempdir().expect("src tempdir");
        let dst_dir = tempfile::tempdir().expect("dst tempdir");

        let (hidden, inter, n_experts) = (256usize, 256usize, 4usize);
        let mut rng = 0x51a0_7160_u64;
        let mut next_bf16_bytes = |n: usize| -> Vec<u8> {
            let mut out = Vec::with_capacity(n * 2);
            for _ in 0..n {
                rng = rng
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let u = ((rng >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0;
                out.extend_from_slice(&bf16::from_f32(u * 0.15).to_le_bytes());
            }
            out
        };

        let mut tensors: Vec<(String, &str, Vec<usize>, Vec<u8>)> = Vec::new();
        tensors.push((
            "model.embed_tokens.weight".to_owned(),
            "BF16",
            vec![16, hidden],
            next_bf16_bytes(16 * hidden),
        ));
        tensors.push((
            "model.layers.0.input_layernorm.weight".to_owned(),
            "BF16",
            vec![hidden],
            next_bf16_bytes(hidden),
        ));
        tensors.push((
            "model.layers.0.mlp.gate.weight".to_owned(),
            "BF16",
            vec![n_experts, hidden],
            next_bf16_bytes(n_experts * hidden),
        ));
        for e in 0..n_experts {
            for (proj, rows, cols) in [
                ("gate_proj", inter, hidden),
                ("up_proj", inter, hidden),
                ("down_proj", hidden, inter),
            ] {
                tensors.push((
                    format!("model.layers.0.mlp.experts.{e}.{proj}.weight"),
                    "BF16",
                    vec![rows, cols],
                    next_bf16_bytes(rows * cols),
                ));
            }
        }
        tensors.push((
            "model.norm.weight".to_owned(),
            "BF16",
            vec![hidden],
            next_bf16_bytes(hidden),
        ));
        tensors.push((
            "lm_head.weight".to_owned(),
            "BF16",
            vec![16, hidden],
            next_bf16_bytes(16 * hidden),
        ));

        // Write single safetensors shard + config.json.
        let mut hdr = serde_json::Map::new();
        let mut off = 0usize;
        for (name, dtype, shape, data) in &tensors {
            let end = off + data.len();
            hdr.insert(
                name.clone(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [off, end],
                }),
            );
            off = end;
        }
        let mut hdr_bytes = serde_json::to_vec(&serde_json::Value::Object(hdr)).unwrap();
        while !hdr_bytes.len().is_multiple_of(8) {
            hdr_bytes.push(b' ');
        }
        let mut f = fs::File::create(src_dir.path().join("model.safetensors")).unwrap();
        f.write_all(&(hdr_bytes.len() as u64).to_le_bytes())
            .unwrap();
        f.write_all(&hdr_bytes).unwrap();
        for (_, _, _, data) in &tensors {
            f.write_all(data).unwrap();
        }
        f.flush().unwrap();
        fs::write(
            src_dir.path().join("config.json"),
            r#"{"model_type":"qwen3_moe","num_hidden_layers":1,"hidden_size":256}"#,
        )
        .unwrap();

        let target = GenericWeightSchemeTarget::from_scheme("qwen3_moe", WeightNameScheme::qwen3());
        let recipe = UniformT16Recipe::asymmetric_t16(3, 4, T16Codebook::GaussS12).unwrap();
        let summary = pack_moe_checkpoint_with_target(
            &target,
            &recipe,
            src_dir.path(),
            dst_dir.path(),
            &GenericT16PackOptions::default(),
        )
        .expect("generic T16 pack");

        assert_eq!(summary.target, "qwen3_moe");
        assert_eq!(summary.num_packed_layers, 1);
        assert!(summary.num_shards >= 2);

        let manifest: GenericQuantManifest = serde_json::from_str(
            &fs::read_to_string(dst_dir.path().join(GENERIC_QUANT_MANIFEST_FILENAME)).unwrap(),
        )
        .unwrap();
        assert_eq!(manifest.format, GENERIC_QUANT_MANIFEST_FORMAT);
        assert_eq!(manifest.t16_state_bits, Some(12));
        assert_eq!(manifest.t16_codebook, Some(T16Codebook::GaussS12));
        assert_eq!(manifest.layers[&0].w1, MoeMatrixFormat::T16K3);
        assert_eq!(manifest.layers[&0].w3, MoeMatrixFormat::T16K3);
        assert_eq!(manifest.layers[&0].w2, MoeMatrixFormat::T16K4);

        let packed_idx = StreamingSourceIndex::open(dst_dir.path()).unwrap();
        let gate_w = &packed_idx.tensors["model.layers.0.mlp.experts.gate_proj.weight"];
        let gate_s = &packed_idx.tensors["model.layers.0.mlp.experts.gate_proj.scale"];
        let down_w = &packed_idx.tensors["model.layers.0.mlp.experts.down_proj.weight"];
        assert_eq!(gate_w.dtype, "U8");
        assert_eq!(gate_w.shape, vec![n_experts, inter, t16_chunk_bytes(3)]);
        assert_eq!(gate_s.dtype, "U8"); // UE4M4 default for GaussS12
        assert_eq!(gate_s.shape, vec![n_experts, inter, 1]);
        assert_eq!(down_w.shape, vec![n_experts, hidden, t16_chunk_bytes(4)]);
    }
}
