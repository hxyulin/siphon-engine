//! Generic HuggingFace PEFT LoRA adapter loading and masked runtime delta application.
//!
//! Supports standard PEFT directories (`adapter_config.json` + `adapter_model.safetensors`) as
//! well as standalone `.safetensors` adapter files (with an optional sibling `adapter_config.json`),
//! arbitrary rank with exact zero-padded BF16 export for Tensor Core / Metal / SIMD GEMMs, and
//! FuseSpec-ready per-token active masking (`token_mask: Option<&[bool]>`).

use std::{
    collections::BTreeMap,
    ops::Range,
    path::{Path, PathBuf},
};

use anyhow::{Context as _, Result, bail, ensure};
use half::{bf16, f16};
use safetensors::{Dtype, SafeTensors, tensor::TensorView};
use serde::{Deserialize, Deserializer, Serialize};

/// Parsed `--lora <path>[:<scale>]` CLI / load specification.
#[derive(Debug, Clone, PartialEq)]
pub struct LoraSpec {
    /// Path to a HuggingFace PEFT directory or `.safetensors` adapter file.
    pub path: PathBuf,
    /// User scale multiplier applied on top of `lora_alpha / r` (or `lora_alpha / sqrt(r)`).
    pub scale: f32,
}

impl LoraSpec {
    /// Parses `<path>` or `<path>:<scale>` (defaulting `scale` to `1.0`).
    ///
    /// Colon-safe and Windows-drive-safe: if `raw` already exists on disk verbatim, it is treated
    /// as a path with `scale = 1.0`. Otherwise, it splits on the last `:` only when the prefix is
    /// non-empty and the suffix parses as a finite `f32`.
    ///
    /// # Errors
    ///
    /// Returns an error if the parsed path is empty or the scale is non-finite.
    pub fn parse(raw: &str) -> Result<Self> {
        let trimmed = raw.trim();
        ensure!(
            !trimmed.is_empty(),
            "--lora specification must not be empty"
        );

        if Path::new(trimmed).exists() {
            return Ok(Self {
                path: PathBuf::from(trimmed),
                scale: 1.0,
            });
        }

        if let Some((head, tail)) = trimmed.rsplit_once(':')
            && !head.is_empty()
            && let Ok(scale) = tail.parse::<f32>()
        {
            ensure!(
                scale.is_finite(),
                "--lora scale must be finite, got {tail:?}"
            );
            return Ok(Self {
                path: PathBuf::from(head),
                scale,
            });
        }

        Ok(Self {
            path: PathBuf::from(trimmed),
            scale: 1.0,
        })
    }

    /// Multiplies the spec's scale by an additional `--lora-scale` factor.
    ///
    /// # Errors
    ///
    /// Returns an error if `multiplier` or the resulting scale is non-finite.
    pub fn with_scale_multiplier(mut self, multiplier: f32) -> Result<Self> {
        ensure!(
            multiplier.is_finite(),
            "--lora-scale must be finite, got {multiplier}"
        );
        self.scale *= multiplier;
        ensure!(
            self.scale.is_finite(),
            "combined LoRA scale must be finite, got {}",
            self.scale
        );
        Ok(self)
    }
}

const fn default_rank() -> usize {
    8
}

const fn default_alpha() -> f32 {
    8.0
}

fn deserialize_target_modules<'de, D>(deserializer: D) -> std::result::Result<Vec<String>, D::Error>
where
    D: Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum TargetModulesWire {
        List(Vec<String>),
        Single(String),
        Null,
    }
    Ok(
        match Option::<TargetModulesWire>::deserialize(deserializer)? {
            Some(TargetModulesWire::List(v)) => v,
            Some(TargetModulesWire::Single(s)) => vec![s],
            Some(TargetModulesWire::Null) | None => Vec::new(),
        },
    )
}

fn deserialize_null_default<'de, D, T>(deserializer: D) -> std::result::Result<T, D::Error>
where
    T: Default + Deserialize<'de>,
    D: Deserializer<'de>,
{
    Ok(Option::<T>::deserialize(deserializer)?.unwrap_or_default())
}

/// Subset of HuggingFace PEFT `adapter_config.json` relevant to LoRA inference.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PeftLoraConfig {
    /// Default LoRA rank `r`.
    #[serde(default = "default_rank")]
    pub r: usize,
    /// Default LoRA scaling numerator `lora_alpha`.
    #[serde(default = "default_alpha")]
    pub lora_alpha: f32,
    /// Rank-stabilized LoRA (`lora_alpha / sqrt(r)` instead of `lora_alpha / r`).
    #[serde(default)]
    pub use_rslora: bool,
    /// Whether the base weight layout is transposed (`Conv1D`-style `[in, out]`).
    #[serde(default)]
    pub fan_in_fan_out: bool,
    /// Per-module rank overrides keyed by suffix or module name.
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub rank_pattern: BTreeMap<String, usize>,
    /// Per-module `lora_alpha` overrides keyed by suffix or module name.
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub alpha_pattern: BTreeMap<String, f32>,
    /// Target module names declared by PEFT (`["q_proj", "v_proj"]` or `"all-linear"`).
    #[serde(default, deserialize_with = "deserialize_target_modules")]
    pub target_modules: Vec<String>,
    /// Optional PEFT adapter type tag (expected `"LORA"` when present).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub peft_type: Option<String>,
}

impl Default for PeftLoraConfig {
    fn default() -> Self {
        Self {
            r: default_rank(),
            lora_alpha: default_alpha(),
            use_rslora: false,
            fan_in_fan_out: false,
            rank_pattern: BTreeMap::new(),
            alpha_pattern: BTreeMap::new(),
            target_modules: Vec::new(),
            peft_type: Some("LORA".to_owned()),
        }
    }
}

impl PeftLoraConfig {
    /// Resolves a pattern override matching `base_key` (longest suffix match first, mirroring
    /// HuggingFace PEFT's `get_pattern_key` semantics).
    fn lookup_pattern<'a, V>(pattern: &'a BTreeMap<String, V>, base_key: &str) -> Option<&'a V> {
        if let Some(v) = pattern.get(base_key) {
            return Some(v);
        }
        let mut best: Option<(usize, &'a V)> = None;
        for (k, v) in pattern {
            let matches = base_key == k
                || base_key
                    .strip_suffix(k.as_str())
                    .is_some_and(|prefix| prefix.ends_with('.'));
            if matches && best.is_none_or(|(best_len, _)| k.len() > best_len) {
                best = Some((k.len(), v));
            }
        }
        best.map(|(_, v)| v)
    }

    /// Computes the effective PEFT alpha scale (`alpha / sqrt(r)` if `use_rslora`, else
    /// `alpha / r`) for a module with normalized key `base_key` and observed tensor `rank`.
    #[must_use]
    pub fn effective_alpha_scale(&self, base_key: &str, rank: usize) -> f32 {
        let alpha = Self::lookup_pattern(&self.alpha_pattern, base_key)
            .copied()
            .unwrap_or(self.lora_alpha);
        let r = rank.max(1) as f32;
        if self.use_rslora {
            alpha / r.sqrt()
        } else {
            alpha / r
        }
    }
}

/// Canonical normalized linear projection target inside a decoder layer.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum LoraTargetModule {
    /// Attention query projection (`self_attn.q_proj` / `mixer.q_proj`).
    QProj,
    /// Attention key projection (`self_attn.k_proj` / `mixer.k_proj`).
    KProj,
    /// Attention value projection (`self_attn.v_proj` / `mixer.v_proj`).
    VProj,
    /// Full-attention output projection (`self_attn.o_proj` / `mixer.o_proj`).
    OProj,
    /// Linear-attention / Gated DeltaNet / Mamba output projection
    /// (`linear_attn.out_proj` / `mixer.out_proj`).
    LinearAttnOutProj,
    /// Dense FFN gate projection (`mlp.gate_proj` / `feed_forward.w1`).
    GateProj,
    /// Dense FFN up projection (`mlp.up_proj` / `feed_forward.w3`).
    UpProj,
    /// Dense FFN down projection (`mlp.down_proj` / `feed_forward.w2`).
    DownProj,
    /// MoE shared-expert gate projection (`mlp.shared_expert.gate_proj`).
    SharedExpertGateProj,
    /// MoE shared-expert up projection (`mlp.shared_expert.up_proj`).
    SharedExpertUpProj,
    /// MoE shared-expert down projection (`mlp.shared_expert.down_proj`).
    SharedExpertDownProj,
    /// Raw normalized module suffix fallback (e.g. DeepSeek MLA projections such as
    /// `self_attn.q_a_proj`, `self_attn.q_b_proj`, `self_attn.kv_a_proj_with_mqa`,
    /// `self_attn.kv_b_proj`, `self_attn.o_a_proj`, `self_attn.o_b_proj`).
    Other(String),
}

impl LoraTargetModule {
    /// Parses a normalized per-layer module suffix (after `layers.<L>.`) into a
    /// [`LoraTargetModule`].
    #[must_use]
    pub fn from_module_suffix(suffix: &str) -> Self {
        match suffix {
            "self_attn.q_proj" | "mixer.q_proj" | "attention.wq" => Self::QProj,
            "self_attn.k_proj" | "mixer.k_proj" | "attention.wk" => Self::KProj,
            "self_attn.v_proj" | "mixer.v_proj" | "attention.wv" => Self::VProj,
            "self_attn.o_proj" | "mixer.o_proj" | "attention.wo" => Self::OProj,
            "linear_attn.out_proj" | "mixer.out_proj" => Self::LinearAttnOutProj,
            "mlp.gate_proj" | "feed_forward.w1" => Self::GateProj,
            "mlp.up_proj" | "feed_forward.w3" | "mixer.up_proj" => Self::UpProj,
            "mlp.down_proj" | "feed_forward.w2" | "mixer.down_proj" => Self::DownProj,
            "mlp.shared_expert.gate_proj" | "mlp.shared_experts.gate_proj" => {
                Self::SharedExpertGateProj
            }
            "mlp.shared_expert.up_proj" | "mlp.shared_experts.up_proj" => Self::SharedExpertUpProj,
            "mlp.shared_expert.down_proj" | "mlp.shared_experts.down_proj" => {
                Self::SharedExpertDownProj
            }
            other => Self::Other(other.to_owned()),
        }
    }
}

/// Strips repeated PEFT `base_model.model.` wrappers and normalizes common HF decoder prefixes
/// (`model.language_model.layers.<L>.<mod>`, `model.layers.<L>.<mod>`,
/// `backbone.layers.<L>.<mod>`, etc.) into `(layer_idx, LoraTargetModule)`.
#[must_use]
pub fn normalize_layer_module(raw_module_key: &str) -> Option<(usize, LoraTargetModule)> {
    let mut key = raw_module_key;
    while let Some(rest) = key.strip_prefix("base_model.model.") {
        key = rest;
    }
    if let Some(rest) = key.strip_prefix("base_model.") {
        key = rest;
    }

    let after_layers = [
        "model.language_model.layers.",
        "language_model.model.layers.",
        "model.layers.",
        "backbone.layers.",
        "transformer.layers.",
        "layers.",
    ]
    .iter()
    .find_map(|prefix| key.strip_prefix(prefix))?;

    let (layer_str, module_suffix) = after_layers.split_once('.')?;
    let layer_idx = layer_str.parse::<usize>().ok()?;
    if module_suffix.is_empty() {
        return None;
    }
    Some((
        layer_idx,
        LoraTargetModule::from_module_suffix(module_suffix),
    ))
}

/// One loaded LoRA `(A, B)` factor pair representing `delta_y = scale * (x @ A^T) @ B^T`.
#[derive(Debug, Clone)]
pub struct LoraPair {
    /// Input feature dimension (`K`).
    pub in_features: usize,
    /// Output feature dimension (`N`).
    pub out_features: usize,
    /// Adapter rank (`r >= 1`).
    pub rank: usize,
    /// Effective total scale (`user_scale * alpha_scale`).
    pub scale: f32,
    /// Down-projection matrix `A` (`[rank, in_features]`, row-major F32).
    pub a: Vec<f32>,
    /// Up-projection matrix `B` (`[out_features, rank]`, row-major F32).
    pub b: Vec<f32>,
}

impl LoraPair {
    /// Zero-pads `rank` up to `rank.next_multiple_of(align)` and pre-multiplies `B` by `scale`,
    /// returning `(padded_rank, a_bf16_bits, b_scaled_bf16_bits)`.
    ///
    /// Zero-padding `A` (`[padded_rank, in_features]`) with trailing zero rows and `B`
    /// (`[out_features, padded_rank]`) with trailing zero columns is mathematically exact
    /// (`[B, 0] @ [A; 0] == B @ A`) and guarantees alignment for BF16 Tensor Core, Metal, and
    /// SIMD GEMM kernels.
    #[must_use]
    pub fn to_padded_bf16(&self, align: usize) -> (usize, Vec<u16>, Vec<u16>) {
        let align = align.max(1);
        let padded_rank = self.rank.next_multiple_of(align);

        let mut a_bf16 = vec![0u16; padded_rank * self.in_features];
        for r in 0..self.rank {
            let row_off = r * self.in_features;
            for i in 0..self.in_features {
                a_bf16[row_off + i] = bf16::from_f32(self.a[row_off + i]).to_bits();
            }
        }

        let mut b_scaled_bf16 = vec![0u16; self.out_features * padded_rank];
        for o in 0..self.out_features {
            let src_off = o * self.rank;
            let dst_off = o * padded_rank;
            for r in 0..self.rank {
                b_scaled_bf16[dst_off + r] =
                    bf16::from_f32(self.b[src_off + r] * self.scale).to_bits();
            }
        }

        (padded_rank, a_bf16, b_scaled_bf16)
    }

    /// Same as [`Self::to_padded_bf16`], returning little-endian BF16 byte buffers ready for
    /// raw device uploads (`MetalBuffer`, `CudaSlice<u8>`, etc.).
    #[must_use]
    pub fn to_padded_bf16_bytes(&self, align: usize) -> (usize, Vec<u8>, Vec<u8>) {
        let (padded_rank, a_u16, b_u16) = self.to_padded_bf16(align);
        let a_bytes = u16_slice_to_le_bytes(&a_u16);
        let b_bytes = u16_slice_to_le_bytes(&b_u16);
        (padded_rank, a_bytes, b_bytes)
    }
}

fn u16_slice_to_le_bytes(xs: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(xs.len() * 2);
    for &x in xs {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

/// Loaded HuggingFace PEFT LoRA adapter indexed by `(layer_idx, LoraTargetModule)`.
#[derive(Debug, Clone)]
pub struct LoraAdapter {
    /// Parsed (or synthesized default) PEFT configuration.
    pub config: PeftLoraConfig,
    /// User-requested global scale multiplier.
    pub user_scale: f32,
    /// Per-layer normalized LoRA pairs.
    pub layers: BTreeMap<(usize, LoraTargetModule), LoraPair>,
    /// Any non-layer LoRA pairs (e.g. `lm_head` or custom top-level modules) keyed by stripped name.
    pub unparsed: BTreeMap<String, LoraPair>,
}

/// Splits a PEFT tensor name into `(base_module_key, is_b_matrix)`.
fn split_lora_ab_key(name: &str) -> Option<(&str, bool)> {
    let stripped = name.strip_suffix(".weight").unwrap_or(name);
    if let Some((base, _adapter)) = stripped.rsplit_once(".lora_A") {
        // Accept `.lora_A` or `.lora_A.<adapter_name>` (e.g. `.lora_A.default`).
        return Some((base, false));
    }
    if let Some((base, _adapter)) = stripped.rsplit_once(".lora_B") {
        return Some((base, true));
    }
    None
}

fn decode_tensor_f32(name: &str, view: &TensorView<'_>) -> Result<(Vec<usize>, Vec<f32>)> {
    let shape = view.shape().to_vec();
    let data = view.data();
    let vals = match view.dtype() {
        Dtype::F32 => {
            ensure!(
                data.len().is_multiple_of(4),
                "{name}: F32 byte length {} not divisible by 4",
                data.len()
            );
            let (chunks, _) = data.as_chunks::<4>();
            chunks.iter().map(|c| f32::from_le_bytes(*c)).collect()
        }
        Dtype::BF16 => {
            ensure!(
                data.len().is_multiple_of(2),
                "{name}: BF16 byte length {} not divisible by 2",
                data.len()
            );
            let (chunks, _) = data.as_chunks::<2>();
            chunks
                .iter()
                .map(|c| bf16::from_bits(u16::from_le_bytes(*c)).to_f32())
                .collect()
        }
        Dtype::F16 => {
            ensure!(
                data.len().is_multiple_of(2),
                "{name}: F16 byte length {} not divisible by 2",
                data.len()
            );
            let (chunks, _) = data.as_chunks::<2>();
            chunks
                .iter()
                .map(|c| f16::from_bits(u16::from_le_bytes(*c)).to_f32())
                .collect()
        }
        other => bail!("{name}: unsupported LoRA tensor dtype {other:?} (expected F32, BF16, F16)"),
    };
    Ok((shape, vals))
}

fn transpose_2d(src: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            dst[c * rows + r] = src[r * cols + c];
        }
    }
    dst
}

impl LoraAdapter {
    /// Loads a HuggingFace PEFT LoRA adapter from a directory (`adapter_config.json` +
    /// `adapter_model.safetensors`) or a direct `.safetensors` file (with optional sibling
    /// `adapter_config.json`).
    ///
    /// # Errors
    ///
    /// Returns an error if the file/config cannot be read, contains non-LoRA PEFT metadata, has
    /// mismatched `lora_A`/`lora_B` pairs or shapes, or yields zero adapter tensors.
    #[expect(
        clippy::too_many_lines,
        reason = "handles PEFT directory/file resolution, config parsing, dtype decoding, and validation"
    )]
    pub fn load(path: &Path, user_scale: f32) -> Result<Self> {
        ensure!(
            user_scale.is_finite(),
            "LoRA scale must be finite, got {user_scale}"
        );

        let (weights_path, config_path) = if path.is_dir() {
            let weights = path.join("adapter_model.safetensors");
            ensure!(
                weights.is_file(),
                "PEFT LoRA directory {} is missing adapter_model.safetensors",
                path.display()
            );
            let cfg = path.join("adapter_config.json");
            (weights, cfg.is_file().then_some(cfg))
        } else {
            ensure!(
                path.is_file(),
                "LoRA adapter path {} does not exist",
                path.display()
            );
            let sibling_cfg = path
                .parent()
                .map(|p| p.join("adapter_config.json"))
                .filter(|p| p.is_file());
            (path.to_path_buf(), sibling_cfg)
        };

        let has_config = config_path.is_some();
        let config = if let Some(cfg_path) = config_path {
            let raw = std::fs::read_to_string(&cfg_path)
                .with_context(|| format!("reading {}", cfg_path.display()))?;
            let cfg: PeftLoraConfig = serde_json::from_str(&raw)
                .with_context(|| format!("parsing {}", cfg_path.display()))?;
            if let Some(ref ptype) = cfg.peft_type {
                ensure!(
                    ptype.eq_ignore_ascii_case("LORA"),
                    "unsupported PEFT adapter type {ptype:?} in {} (expected \"LORA\")",
                    cfg_path.display()
                );
            }
            cfg
        } else {
            PeftLoraConfig::default()
        };

        let bytes = std::fs::read(&weights_path)
            .with_context(|| format!("reading {}", weights_path.display()))?;
        let st = SafeTensors::deserialize(&bytes)
            .with_context(|| format!("parsing safetensors {}", weights_path.display()))?;

        let mut raw_pairs: BTreeMap<String, (Option<String>, Option<String>)> = BTreeMap::new();
        for name in st.names() {
            if let Some((base, is_b)) = split_lora_ab_key(name) {
                let entry = raw_pairs.entry(base.to_owned()).or_default();
                if is_b {
                    entry.1 = Some((*name).to_owned());
                } else {
                    entry.0 = Some((*name).to_owned());
                }
            }
        }
        ensure!(
            !raw_pairs.is_empty(),
            "no lora_A / lora_B tensors found in {}",
            weights_path.display()
        );

        let mut layers = BTreeMap::new();
        let mut unparsed = BTreeMap::new();
        for (base_key, (a_name_opt, b_name_opt)) in raw_pairs {
            let a_name = a_name_opt
                .with_context(|| format!("LoRA module {base_key} is missing lora_A tensor"))?;
            let b_name = b_name_opt
                .with_context(|| format!("LoRA module {base_key} is missing lora_B tensor"))?;
            let (a_shape, a_raw) = decode_tensor_f32(&a_name, &st.tensor(&a_name)?)?;
            let (b_shape, b_raw) = decode_tensor_f32(&b_name, &st.tensor(&b_name)?)?;
            ensure!(
                a_shape.len() == 2 && b_shape.len() == 2,
                "LoRA module {base_key} expects 2D tensors, got A={a_shape:?} B={b_shape:?}"
            );
            let rank = a_shape[0];
            let in_orig = a_shape[1];
            let out_orig = b_shape[0];
            ensure!(
                rank > 0 && b_shape[1] == rank,
                "LoRA module {base_key} rank mismatch: A={a_shape:?}, B={b_shape:?}"
            );

            let (in_features, out_features, a, b) = if config.fan_in_fan_out {
                // `fan_in_fan_out`: delta = (B @ A)^T = A^T @ B^T, so effective
                // A' = B^T ([rank, out_orig]) and B' = A^T ([in_orig, rank]).
                (
                    out_orig,
                    in_orig,
                    transpose_2d(&b_raw, out_orig, rank),
                    transpose_2d(&a_raw, rank, in_orig),
                )
            } else {
                (in_orig, out_orig, a_raw, b_raw)
            };

            let stripped_key = {
                let mut k = base_key.as_str();
                while let Some(rest) = k.strip_prefix("base_model.model.") {
                    k = rest;
                }
                k.strip_prefix("base_model.").unwrap_or(k)
            };

            let alpha_scale = if has_config {
                config.effective_alpha_scale(stripped_key, rank)
            } else {
                1.0
            };
            let pair = LoraPair {
                in_features,
                out_features,
                rank,
                scale: user_scale * alpha_scale,
                a,
                b,
            };

            if let Some(key) = normalize_layer_module(&base_key) {
                layers.insert(key, pair);
            } else {
                unparsed.insert(stripped_key.to_owned(), pair);
            }
        }

        Ok(Self {
            config,
            user_scale,
            layers,
            unparsed,
        })
    }

    /// Writes a valid HuggingFace PEFT LoRA directory (`adapter_config.json` +
    /// `adapter_model.safetensors`) containing F32 `lora_A.weight` and `lora_B.weight` tensors.
    ///
    /// Each entry in `pairs` is `(module_prefix, pair)`, producing
    /// `<module_prefix>.lora_A.weight` (`[rank, in_features]`) and
    /// `<module_prefix>.lora_B.weight` (`[out_features, rank]`).
    ///
    /// # Errors
    ///
    /// Returns an error if directory creation, serialization, or file I/O fails.
    pub fn save_peft(
        dir: &Path,
        config: &PeftLoraConfig,
        pairs: &[(String, &LoraPair)],
    ) -> Result<()> {
        std::fs::create_dir_all(dir)
            .with_context(|| format!("creating PEFT LoRA dir {}", dir.display()))?;

        let cfg_json =
            serde_json::to_string_pretty(config).context("serializing adapter_config.json")?;
        std::fs::write(dir.join("adapter_config.json"), cfg_json)
            .with_context(|| format!("writing {}/adapter_config.json", dir.display()))?;

        let mut owned: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::with_capacity(pairs.len() * 2);
        for (prefix, pair) in pairs {
            ensure!(
                pair.a.len() == pair.rank * pair.in_features,
                "LoraPair {prefix} A length {} != {}*{}",
                pair.a.len(),
                pair.rank,
                pair.in_features
            );
            ensure!(
                pair.b.len() == pair.out_features * pair.rank,
                "LoraPair {prefix} B length {} != {}*{}",
                pair.b.len(),
                pair.out_features,
                pair.rank
            );
            let mut a_bytes = Vec::with_capacity(pair.a.len() * 4);
            for &v in &pair.a {
                a_bytes.extend_from_slice(&v.to_le_bytes());
            }
            let mut b_bytes = Vec::with_capacity(pair.b.len() * 4);
            for &v in &pair.b {
                b_bytes.extend_from_slice(&v.to_le_bytes());
            }
            owned.push((
                format!("{prefix}.lora_A.weight"),
                vec![pair.rank, pair.in_features],
                a_bytes,
            ));
            owned.push((
                format!("{prefix}.lora_B.weight"),
                vec![pair.out_features, pair.rank],
                b_bytes,
            ));
        }

        let mut views = Vec::with_capacity(owned.len());
        for (name, shape, bytes) in &owned {
            let tv = TensorView::new(Dtype::F32, shape.clone(), bytes)
                .with_context(|| format!("building TensorView for {name}"))?;
            views.push((name.as_str(), tv));
        }
        let st_bytes =
            safetensors::serialize(views, None).context("serializing adapter_model.safetensors")?;
        std::fs::write(dir.join("adapter_model.safetensors"), st_bytes)
            .with_context(|| format!("writing {}/adapter_model.safetensors", dir.display()))?;
        Ok(())
    }

    /// Looks up a layer's canonical target module LoRA pair.
    #[must_use]
    pub fn get(&self, layer: usize, module: &LoraTargetModule) -> Option<&LoraPair> {
        self.layers.get(&(layer, module.clone()))
    }

    /// Looks up a layer's non-canonical raw module suffix (e.g. DeepSeek MLA `self_attn.q_a_proj`).
    #[must_use]
    pub fn get_other(&self, layer: usize, suffix: &str) -> Option<&LoraPair> {
        self.layers
            .get(&(layer, LoraTargetModule::Other(suffix.to_owned())))
    }

    /// Total number of loaded LoRA `(A, B)` pairs (layer-normalized + unparsed).
    #[must_use]
    pub fn len(&self) -> usize {
        self.layers.len() + self.unparsed.len()
    }

    /// Returns `true` if no LoRA pairs are loaded.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.layers.is_empty() && self.unparsed.is_empty()
    }

    /// Maximum rank across all loaded pairs (`0` if empty).
    #[must_use]
    pub fn max_rank(&self) -> usize {
        self.layers
            .values()
            .chain(self.unparsed.values())
            .map(|p| p.rank)
            .max()
            .unwrap_or(0)
    }

    /// Number of distinct layer indices containing at least one LoRA pair.
    #[must_use]
    pub fn active_layer_count(&self) -> usize {
        let mut distinct = std::collections::BTreeSet::new();
        for &(l, _) in self.layers.keys() {
            distinct.insert(l);
        }
        distinct.len()
    }
}

/// Converts an optional FuseSpec per-token active mask into contiguous `[start..end)` row runs
/// where LoRA should be applied.
///
/// - `token_mask == None`: returns `[0..n_toks]` (when `n_toks > 0`).
/// - `token_mask == Some(mask)`: returns maximal contiguous runs where `mask[t]` is `true`.
#[must_use]
pub fn active_mask_runs(n_toks: usize, token_mask: Option<&[bool]>) -> Vec<Range<usize>> {
    if n_toks == 0 {
        return Vec::new();
    }
    let Some(mask) = token_mask else {
        return std::iter::once(0..n_toks).collect();
    };
    let mut runs = Vec::new();
    let mut start: Option<usize> = None;
    for t in 0..n_toks {
        let active = mask.get(t).copied().unwrap_or(false);
        match (start, active) {
            (None, true) => start = Some(t),
            (Some(s), false) => {
                runs.push(s..t);
                start = None;
            }
            _ => {}
        }
    }
    if let Some(s) = start {
        runs.push(s..n_toks);
    }
    runs
}

/// CPU FP32 reference LoRA delta application:
/// `y[t, :] += pair.scale * (x[t, :] @ A^T) @ B^T` for every active token row `t`.
///
/// When `token_mask` is `Some(mask)`, row `t` is left completely untouched if
/// `!mask.get(t).copied().unwrap_or(false)` (FuseSpec unified verify+draft semantics).
pub fn apply_lora_f32(
    x: &[f32],
    y: &mut [f32],
    n_toks: usize,
    pair: &LoraPair,
    token_mask: Option<&[bool]>,
) {
    debug_assert!(x.len() >= n_toks * pair.in_features);
    debug_assert!(y.len() >= n_toks * pair.out_features);
    if pair.scale == 0.0 || n_toks == 0 {
        return;
    }
    let mut mid = vec![0.0f32; pair.rank];
    for t in 0..n_toks {
        if token_mask.is_some_and(|m| !m.get(t).copied().unwrap_or(false)) {
            continue;
        }
        let x_row = &x[t * pair.in_features..(t + 1) * pair.in_features];
        for (r, m_slot) in mid.iter_mut().enumerate() {
            let a_row = &pair.a[r * pair.in_features..(r + 1) * pair.in_features];
            let mut acc = 0.0f32;
            for (&xv, &av) in x_row.iter().zip(a_row) {
                acc += xv * av;
            }
            *m_slot = acc;
        }
        let y_row = &mut y[t * pair.out_features..(t + 1) * pair.out_features];
        for (o, y_slot) in y_row.iter_mut().enumerate() {
            let b_row = &pair.b[o * pair.rank..(o + 1) * pair.rank];
            let mut acc = 0.0f32;
            for (&mv, &bv) in mid.iter().zip(b_row) {
                acc += mv * bv;
            }
            *y_slot += pair.scale * acc;
        }
    }
}

/// CPU packed-BF16 reference LoRA delta application (`x_bytes`: `[n_toks, in_features]` LE BF16,
/// `y_bytes`: `[n_toks, out_features]` LE BF16 updated in place).
///
/// When `token_mask` is `Some(mask)`, row `t` is left completely untouched if
/// `!mask.get(t).copied().unwrap_or(false)`.
pub fn apply_lora_bf16(
    x_bytes: &[u8],
    y_bytes: &mut [u8],
    n_toks: usize,
    pair: &LoraPair,
    token_mask: Option<&[bool]>,
) {
    debug_assert!(x_bytes.len() >= n_toks * pair.in_features * 2);
    debug_assert!(y_bytes.len() >= n_toks * pair.out_features * 2);
    if pair.scale == 0.0 || n_toks == 0 {
        return;
    }
    let mut x_row = vec![0.0f32; pair.in_features];
    let mut mid = vec![0.0f32; pair.rank];
    for t in 0..n_toks {
        if token_mask.is_some_and(|m| !m.get(t).copied().unwrap_or(false)) {
            continue;
        }
        let xb = &x_bytes[t * pair.in_features * 2..(t + 1) * pair.in_features * 2];
        let (x_chunks, _) = xb.as_chunks::<2>();
        for (dst, c) in x_row.iter_mut().zip(x_chunks) {
            *dst = bf16::from_bits(u16::from_le_bytes(*c)).to_f32();
        }
        for (r, m_slot) in mid.iter_mut().enumerate() {
            let a_row = &pair.a[r * pair.in_features..(r + 1) * pair.in_features];
            let mut acc = 0.0f32;
            for (&xv, &av) in x_row.iter().zip(a_row) {
                acc += xv * av;
            }
            *m_slot = acc;
        }
        let yb = &mut y_bytes[t * pair.out_features * 2..(t + 1) * pair.out_features * 2];
        let (y_chunks, _) = yb.as_chunks_mut::<2>();
        for (o, y_slot) in y_chunks.iter_mut().enumerate() {
            let b_row = &pair.b[o * pair.rank..(o + 1) * pair.rank];
            let mut acc = 0.0f32;
            for (&mv, &bv) in mid.iter().zip(b_row) {
                acc += mv * bv;
            }
            let cur = bf16::from_bits(u16::from_le_bytes(*y_slot)).to_f32();
            let updated = bf16::from_f32(cur + pair.scale * acc).to_bits();
            *y_slot = updated.to_le_bytes();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_lora_spec_variants() {
        let s1 = LoraSpec::parse("/tmp/my_lora").expect("plain path");
        assert_eq!(s1.path, PathBuf::from("/tmp/my_lora"));
        assert!((s1.scale - 1.0).abs() < 1e-6);

        let s2 = LoraSpec::parse("/tmp/my_lora:0.75").expect("scaled path");
        assert_eq!(s2.path, PathBuf::from("/tmp/my_lora"));
        assert!((s2.scale - 0.75).abs() < 1e-6);

        let s3 = LoraSpec::parse(r"C:\models\adapter:1.5").expect("windows drive path with scale");
        assert_eq!(s3.path, PathBuf::from(r"C:\models\adapter"));
        assert!((s3.scale - 1.5).abs() < 1e-6);

        let s4 = LoraSpec::parse(r"C:\models\adapter").expect("windows drive path without scale");
        assert_eq!(s4.path, PathBuf::from(r"C:\models\adapter"));
        assert!((s4.scale - 1.0).abs() < 1e-6);

        let s5 = LoraSpec::parse("/tmp/my_lora:-0.5").expect("negative scale");
        assert_eq!(s5.path, PathBuf::from("/tmp/my_lora"));
        assert!((s5.scale + 0.5).abs() < 1e-6);

        let tmp = tempfile::tempdir().expect("tempdir");
        let colon_dir = tmp.path().join("adapter:0.5");
        std::fs::create_dir_all(&colon_dir).expect("mkdir");
        let s6 = LoraSpec::parse(&colon_dir.to_string_lossy()).expect("existing colon path");
        assert_eq!(s6.path, colon_dir);
        assert!((s6.scale - 1.0).abs() < 1e-6);
    }

    #[test]
    fn normalize_community_qwen4_and_deepseek_keys() {
        // Ash-Eriga/Qwen4-35B-A3B-Thinkingless
        assert_eq!(
            normalize_layer_module(
                "base_model.model.model.language_model.layers.22.mlp.shared_expert.down_proj"
            ),
            Some((22, LoraTargetModule::SharedExpertDownProj))
        );
        // AtomicChat/Qwen4-35B-A3B-Pi-LoRA
        assert_eq!(
            normalize_layer_module("base_model.model.model.layers.39.self_attn.q_proj"),
            Some((39, LoraTargetModule::QProj))
        );
        assert_eq!(
            normalize_layer_module("base_model.model.model.layers.39.self_attn.v_proj"),
            Some((39, LoraTargetModule::VProj))
        );
        // Double base_model wrapper + backbone prefix
        assert_eq!(
            normalize_layer_module(
                "base_model.model.base_model.model.backbone.layers.3.mixer.out_proj"
            ),
            Some((3, LoraTargetModule::LinearAttnOutProj))
        );
        // DeepSeek MLA raw fallback
        assert_eq!(
            normalize_layer_module("base_model.model.model.layers.5.self_attn.q_a_proj"),
            Some((5, LoraTargetModule::Other("self_attn.q_a_proj".to_owned())))
        );
        assert_eq!(
            normalize_layer_module("base_model.model.model.layers.5.self_attn.kv_a_proj_with_mqa"),
            Some((
                5,
                LoraTargetModule::Other("self_attn.kv_a_proj_with_mqa".to_owned())
            ))
        );
    }

    #[test]
    fn peft_save_load_roundtrip_and_rslora() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let cfg = PeftLoraConfig {
            r: 4,
            lora_alpha: 8.0,
            use_rslora: true,
            fan_in_fan_out: false,
            rank_pattern: BTreeMap::new(),
            alpha_pattern: BTreeMap::from([("down_proj".to_owned(), 16.0)]),
            target_modules: vec!["down_proj".to_owned(), "q_proj".to_owned()],
            peft_type: Some("LORA".to_owned()),
        };
        let p_down = LoraPair {
            in_features: 8,
            out_features: 6,
            rank: 4,
            scale: 1.0,
            a: (0..32).map(|i| (i as f32) * 0.05 - 0.5).collect(),
            b: (0..24).map(|i| (i as f32) * 0.03 - 0.2).collect(),
        };
        let p_q = LoraPair {
            in_features: 8,
            out_features: 8,
            rank: 4,
            scale: 1.0,
            a: (0..32).map(|i| ((i % 7) as f32) * 0.1).collect(),
            b: (0..32).map(|i| ((i % 5) as f32) * 0.1).collect(),
        };
        LoraAdapter::save_peft(
            tmp.path(),
            &cfg,
            &[
                (
                    "base_model.model.model.language_model.layers.22.mlp.shared_expert.down_proj"
                        .to_owned(),
                    &p_down,
                ),
                (
                    "base_model.model.model.layers.39.self_attn.q_proj".to_owned(),
                    &p_q,
                ),
            ],
        )
        .expect("save_peft");

        let loaded = LoraAdapter::load(tmp.path(), 0.5).expect("load dir");
        assert_eq!(loaded.len(), 2);
        assert_eq!(loaded.active_layer_count(), 2);
        let ld_down = loaded
            .get(22, &LoraTargetModule::SharedExpertDownProj)
            .expect("layer 22 shared_expert.down_proj");
        // alpha_pattern matches "down_proj" => alpha=16, rslora => 16 / sqrt(4) = 8, * user_scale 0.5 = 4.0
        assert!((ld_down.scale - 4.0).abs() < 1e-5);
        assert_eq!(ld_down.in_features, 8);
        assert_eq!(ld_down.out_features, 6);

        let ld_q = loaded
            .get(39, &LoraTargetModule::QProj)
            .expect("layer 39 q_proj");
        // default alpha=8, rslora => 8 / sqrt(4) = 4, * user_scale 0.5 = 2.0
        assert!((ld_q.scale - 2.0).abs() < 1e-5);

        // Also test loading the safetensors file directly (auto-picks up sibling adapter_config.json).
        let direct = LoraAdapter::load(&tmp.path().join("adapter_model.safetensors"), 1.0)
            .expect("load file");
        assert_eq!(direct.len(), 2);
        assert!(
            (direct
                .get(22, &LoraTargetModule::SharedExpertDownProj)
                .expect("down")
                .scale
                - 8.0)
                .abs()
                < 1e-5
        );
    }

    #[test]
    fn padded_bf16_and_masked_apply_exactness() {
        let pair = LoraPair {
            in_features: 8,
            out_features: 6,
            rank: 3,
            scale: 1.5,
            a: (0..24).map(|i| ((i as f32) - 10.0) * 0.05).collect(),
            b: (0..18).map(|i| ((i as f32) - 8.0) * 0.04).collect(),
        };
        let (pr, a_pad, b_pad) = pair.to_padded_bf16(16);
        assert_eq!(pr, 16);
        assert_eq!(a_pad.len(), 16 * 8);
        assert_eq!(b_pad.len(), 6 * 16);

        let x = [
            0.25f32, -0.5, 0.75, 0.125, -0.25, 0.5, -0.125, 0.375, // tok 0
            -0.5, 0.25, -0.125, 0.625, 0.5, -0.75, 0.25, -0.25, // tok 1
        ];
        let base_y = [1.0f32; 12];

        // Masked F32: token 0 untouched, token 1 updated.
        let mut y_masked = base_y;
        apply_lora_f32(&x, &mut y_masked, 2, &pair, Some(&[false, true]));
        assert_eq!(&y_masked[..6], &base_y[..6]);

        // Unmasked F32 should match padded BF16 GEMM closely on token 1.
        let mut y_full = base_y;
        apply_lora_f32(&x, &mut y_full, 2, &pair, None);
        assert_eq!(&y_masked[6..], &y_full[6..]);

        // Compare token 1 delta against padded BF16 matmul.
        for o in 0..6 {
            let mut mid = [0.0f32; 16];
            for (r, m_slot) in mid.iter_mut().enumerate() {
                let mut acc = 0.0f32;
                for i in 0..8 {
                    let av = bf16::from_bits(a_pad[r * 8 + i]).to_f32();
                    acc += x[8 + i] * av;
                }
                *m_slot = bf16::from_f32(acc).to_f32();
            }
            let mut delta = 0.0f32;
            for (r, &mv) in mid.iter().enumerate() {
                let bv = bf16::from_bits(b_pad[o * 16 + r]).to_f32();
                delta += mv * bv;
            }
            assert!(
                ((base_y[6 + o] + delta) - y_full[6 + o]).abs() < 2e-2,
                "o={o}: padded={} ref={}",
                base_y[6 + o] + delta,
                y_full[6 + o]
            );
        }

        // Masked BF16 byte path: token 0 untouched bit-for-bit, token 1 matches F32 closely.
        let x_bf16: Vec<u8> = x
            .iter()
            .flat_map(|&v| bf16::from_f32(v).to_bits().to_le_bytes())
            .collect();
        let mut y_bf16: Vec<u8> = base_y
            .iter()
            .flat_map(|&v| bf16::from_f32(v).to_bits().to_le_bytes())
            .collect();
        let y_bf16_orig = y_bf16.clone();
        apply_lora_bf16(&x_bf16, &mut y_bf16, 2, &pair, Some(&[false, true]));
        assert_eq!(&y_bf16[..12], &y_bf16_orig[..12]);
        for o in 0..6 {
            let got = bf16::from_bits(u16::from_le_bytes([
                y_bf16[12 + o * 2],
                y_bf16[12 + o * 2 + 1],
            ]))
            .to_f32();
            assert!((got - y_full[6 + o]).abs() < 2e-2);
        }

        assert_eq!(active_mask_runs(4, None), vec![0..4]);
        assert_eq!(
            active_mask_runs(4, Some(&[false, false, false, false])),
            vec![]
        );
        assert_eq!(
            active_mask_runs(5, Some(&[false, true, true, false, true])),
            vec![1..3, 4..5]
        );
    }

    #[test]
    fn bf16_f16_dtypes_and_fan_in_fan_out() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let cfg = PeftLoraConfig {
            r: 2,
            lora_alpha: 2.0,
            use_rslora: false,
            fan_in_fan_out: true,
            ..PeftLoraConfig::default()
        };
        std::fs::write(
            tmp.path().join("adapter_config.json"),
            serde_json::to_string(&cfg).expect("json"),
        )
        .expect("write cfg");
        // Stored as BF16 A=[2, 3], F16 B=[4, 2]
        let a_vals = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let b_vals = [0.5f32, -0.5, 1.0, -1.0, 0.25, 0.75, -0.25, 0.5];
        let a_bytes: Vec<u8> = a_vals
            .iter()
            .flat_map(|&v| bf16::from_f32(v).to_bits().to_le_bytes())
            .collect();
        let b_bytes: Vec<u8> = b_vals
            .iter()
            .flat_map(|&v| f16::from_f32(v).to_bits().to_le_bytes())
            .collect();
        let st = safetensors::serialize(
            [
                (
                    "model.layers.0.self_attn.o_proj.lora_A.weight",
                    TensorView::new(Dtype::BF16, vec![2, 3], &a_bytes).expect("tv a"),
                ),
                (
                    "model.layers.0.self_attn.o_proj.lora_B.weight",
                    TensorView::new(Dtype::F16, vec![4, 2], &b_bytes).expect("tv b"),
                ),
            ],
            None,
        )
        .expect("serialize");
        std::fs::write(tmp.path().join("adapter_model.safetensors"), st).expect("write st");

        let adapter = LoraAdapter::load(tmp.path(), 1.0).expect("load");
        let pair = adapter.get(0, &LoraTargetModule::OProj).expect("o_proj");
        // fan_in_fan_out swapped in/out: in=4, out=3, rank=2
        assert_eq!(pair.in_features, 4);
        assert_eq!(pair.out_features, 3);
        assert_eq!(pair.rank, 2);
        // A' = B^T: A'[0, 1] == B[1, 0] == 1.0
        assert!((pair.a[1] - 1.0).abs() < 1e-3);
        // B' = A^T: B'[2, 1] == A[1, 2] == 6.0
        assert!((pair.b[2 * 2 + 1] - 6.0).abs() < 1e-2);
    }
}
