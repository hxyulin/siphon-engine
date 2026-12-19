use std::{fs, path::Path};

use anyhow::Context as _;
use serde::{Deserialize, Serialize};

/// Text-model hyperparameters read from the checkpoint's `config.json`.
///
/// Only the fields the engine uses are listed; serde ignores the rest.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct TextConfig {
    /// Width of the text decoder's residual stream.
    pub hidden_size: usize,
    /// Number of distinct decoder layers before expanding the loop.
    pub num_hidden_layers: usize,
    /// Number of embedding rows, including padding.
    pub vocab_size: usize,
    /// Number of vocabulary entries before padding.
    pub unpadded_vocab_size: usize,
    /// Number of query heads in each decoder layer.
    pub num_attention_heads: usize,
    /// Number of key and value heads in each decoder layer.
    pub num_key_value_heads: usize,
    /// Width of one query, key, or value head.
    pub head_dim: usize,
    /// Width of the per-head relative-position features.
    pub d_rel: usize,
    /// Distances with a learned relative bias; the bias is zero at and beyond it.
    pub rel_extent: usize,
    /// Global layers scale queries up past this position.
    pub log_scaling_n_floor: usize,
    /// Strength of logarithmic query scaling in global attention.
    pub log_scaling_alpha: f32,
    /// L2 clipping threshold for attention queries and keys.
    pub qk_l2_clip_threshold: f32,
    /// L2 clipping threshold for relative-position attention features.
    pub rel_l2_clip_threshold: f32,
    /// Width in tokens of the causal short convolution.
    pub sconv_kernel_size: usize,
    /// A new block state starts at every layer index divisible by this.
    pub n_layers_per_attn_res_block: usize,
    /// Soft cap applied to the MLP gate projection.
    pub mlp_gate_softcap: f32,
    /// Soft cap applied to the MLP up projection.
    pub mlp_up_softcap: f32,
    /// Sum of the normalized weights assigned by the expert router.
    pub route_scale: f32,
    /// Epsilon used by RMS normalization.
    pub rms_norm_eps: f32,
    /// Number of experts available to the router in each layer.
    pub n_routed_experts: usize,
    /// Number of experts selected per token by the router.
    pub num_experts_per_tok: usize,
    /// Per-expert FFN width.
    pub intermediate_size: usize,
    /// Number of positions kept by sliding-window attention.
    pub sliding_window_size: usize,
    /// Layers that use sliding-window attention; the rest attend globally.
    pub local_layer_ids: Vec<usize>,
    /// Soft cap applied to the final vocabulary logits.
    pub final_logit_softcapping: f32,
    /// Layer range and pass count of the repeated decoder core.
    pub loop_config: LoopConfig,
    /// The longest sequence the model supports, 1,048,576 for Inkling 2 Mini (the same as
    /// `mtp_config.max_position_embeddings`).
    pub model_max_length: usize,
}

/// The block of layers `core_start..core_end` runs `num_passes` times with shared weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoopConfig {
    /// First decoder-layer index in the repeated core.
    pub core_start: usize,
    /// Exclusive end of the repeated core's layer range.
    pub core_end: usize,
    /// Number of times the model visits the core with shared weights.
    pub num_passes: usize,
    /// Rank of the message gates' down projection.
    pub gate_rank: usize,
}

#[derive(Deserialize)]
struct ConfigFile {
    text_config: TextConfig,
}

impl TextConfig {
    /// Reads `text_config` from `<model_dir>/config.json`.
    ///
    /// # Errors
    ///
    /// Returns an error if the file cannot be read or the text configuration cannot be
    /// deserialized.
    pub fn load(model_dir: impl AsRef<Path>) -> anyhow::Result<Self> {
        let path = model_dir.as_ref().join("config.json");
        let text =
            fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
        let file: ConfigFile =
            serde_json::from_str(&text).with_context(|| format!("parsing {}", path.display()))?;
        Ok(file.text_config)
    }

    /// Decoder-layer visits per token, counting each pass through the looped core.
    #[must_use]
    pub fn layer_visits(&self) -> usize {
        self.layers(self.loop_config.num_passes).count()
    }

    /// The layer index of each visit when the looped core runs `passes` times.
    #[must_use]
    pub fn visit_layers(&self, passes: usize) -> Vec<usize> {
        self.layers(passes).collect()
    }

    fn layers(&self, passes: usize) -> impl Iterator<Item = usize> {
        let LoopConfig {
            core_start,
            core_end,
            ..
        } = self.loop_config;
        let core = (0..passes).flat_map(move |_| core_start..core_end);
        (0..core_start)
            .chain(core)
            .chain(core_end..self.num_hidden_layers)
    }

    /// For each visit, the format of its global cache under `kv` (see
    /// [`crate::KvFormat::cache_format`]), or `None` for a sliding visit.
    #[must_use]
    pub fn cache_formats(
        &self,
        passes: usize,
        kv: crate::KvFormat,
    ) -> Vec<Option<crate::KvFormat>> {
        let mut global = 0;
        self.layers(passes)
            .map(|layer| {
                if self.is_sliding(layer) {
                    return None;
                }
                global += 1;
                Some(kv.cache_format(global - 1))
            })
            .collect()
    }

    /// Bytes one position takes in one sequence's global caches, keys and values.
    #[must_use]
    pub fn global_cache_bytes(&self, passes: usize, kv: crate::KvFormat) -> usize {
        let dims = self.num_key_value_heads * self.head_dim;
        self.cache_formats(passes, kv)
            .into_iter()
            .flatten()
            .map(|f| 2 * f.row_bytes(dims))
            .sum()
    }

    /// Whether `layer` uses sliding-window attention.
    #[must_use]
    pub fn is_sliding(&self, layer: usize) -> bool {
        self.local_layer_ids.contains(&layer)
    }
}
