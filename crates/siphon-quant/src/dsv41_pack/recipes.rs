//! DeepSeek-V4.1 packing recipes, canonical knapsack bit-allocation schedules, options, and
//! `dsv41_quant.json` manifest types.

use std::path::PathBuf;

use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};

use crate::dsv41_ldlq::Dsv41LdlqConfig;
use siphon_runtime::absvq::MoeMatrixFormat;
pub use siphon_runtime::dsv41::quant_manifest::{
    DSV41_MANIFEST_FILENAME, DSV41_MANIFEST_FORMAT, Dsv41LayerQuantSpec, Dsv41QuantManifest,
    T16Codebook,
};

/// Maximum bytes per non-layer output shard (embed/head/mtp/vision).
pub(super) use crate::streaming_io::MAX_SHARD_BYTES as MAX_MISC_SHARD_BYTES;

macro_rules! define_dsv41_recipes {
    ($($variant:ident => $canon:literal $(| $alias:literal)*),+ $(,)?) => {
        /// Supported DeepSeek-V4.1 packing recipes.
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
        pub enum Dsv41PackRecipe {
            $(
                #[serde(rename = $canon)]
                $variant,
            )+
        }

        impl Dsv41PackRecipe {
            /// All accepted CLI recipe names and aliases (single source of truth for `siphon pack`).
            pub const ALL_CLI_NAMES: &'static [&'static str] = &[
                $($canon, $($alias,)*)+
            ];

            /// Parses a CLI `--recipe` string into a [`Dsv41PackRecipe`].
            pub fn parse(s: &str) -> Result<Self> {
                match s {
                    $($canon $(| $alias)* => Ok(Self::$variant),)+
                    other => bail!("unknown DeepSeek-V4.1 pack recipe `{other}`"),
                }
            }

            /// Canonical string identifier for manifests and logs.
            #[must_use]
            pub const fn as_str(self) -> &'static str {
                match self {
                    $(Self::$variant => $canon,)+
                }
            }
        }
    };
}

define_dsv41_recipes! {
    Spark2x3Bpw => "spark-2x-3bpw" | "3bpw",
    Spark2x29Bpw => "spark-2x-2.9bpw" | "spark-2x-2.7bpw" | "2.9bpw" | "2.7bpw",
    Spark2xW2Nvfp4 => "spark-2x-w2-nvfp4" | "w2-nvfp4",
    Spark2xBackHeavy => "spark-2x-backheavy" | "backheavy",
    Spark2xHeavy26Bpw => "spark-2x-heavy-2.6bpw" | "heavy-2.6bpw",
    Spark2xDenseNvfp4 => "spark-2x-dense-nvfp4" | "dense-nvfp4",
    Spark2x24BpwAsym => "spark-2x-2.4bpw-asym" | "2.4bpw-asym" | "2.4bpw",
    Spark1x2Bpw => "spark-1x-2bpw" | "1x-2bpw" | "2bpw",
    Spark1xExtreme => "spark-1x-extreme" | "1x-extreme",
    Qtip256Bpw => "qtip-2.56bpw" | "qtip-k5" | "qtip_v2_k5" | "qtipv2k5",
    Qtip206Bpw => "qtip-2.06bpw" | "qtip-k4" | "qtip_v2_k4" | "qtipv2k4",
    Qtip156Bpw => "qtip-1.56bpw" | "qtip-k3" | "qtip_v2_k3" | "qtipv2k3",
    Qtip168GibAsym => "qtip-168gib-asym",
    Qtip138GibAsym => "qtip-138gib-asym",
    Qtip120GibAsym => "qtip-120gib-asym",
    Qtip306Bpw => "qtip-3.06bpw" | "qtip-k6" | "qtip_v2_k6" | "qtipv2k6",
    Qtip356Bpw => "qtip-3.56bpw" | "qtip-k7" | "qtip_v2_k7" | "qtipv2k7",
    Qtip225GibAsym => "qtip-225gib-asym",
    T16106Bpw => "t16-1.06bpw" | "t16-k2" | "t16_k2" | "t16k2",
    T16156Bpw => "t16-1.56bpw" | "t16-k3" | "t16_k3" | "t16k3",
    T16206Bpw => "t16-2.06bpw" | "t16-k4" | "t16_k4" | "t16k4",
    T16256Bpw => "t16-2.56bpw" | "t16-k5" | "t16_k5" | "t16k5",
    T16306Bpw => "t16-3.06bpw" | "t16-k6" | "t16_k6" | "t16k6",
    T16356Bpw => "t16-3.56bpw" | "t16-k7" | "t16_k7" | "t16k7",
    T16406Bpw => "t16-4.06bpw" | "t16-k8" | "t16_k8" | "t16k8",
    T16225GibAsym => "t16-225gib-asym",
    T16Knapsack102GMac => "t16-102g-mac" | "t16-102g",
    T16Knapsack102GMacV2 => "t16-102g-mac-v2" | "t16-102g-v2",
    T16Knapsack102GMacV3 => "t16-102g-mac-v3" | "t16-102g-v3",
    T16Knapsack102GMacS12V2 => "t16-102g-mac-s12-v2" | "t16-102g-v4",
    T16Knapsack120GS12 => "t16-120g-s12",
    T16Knapsack92GProS12 => "t16-92g-pro-s12" | "t16-92g-s12",
    T16Knapsack92GPro => "t16-92g-pro" | "t16-92g",
    T16Knapsack124G => "t16-124g-knapsack" | "t16-124g",
    T16Knapsack137G => "t16-137g-knapsack" | "t16-137g",
    T16Knapsack167G => "t16-167g-knapsack" | "t16-167g",
    Nvfp4 => "nvfp4",
}

#[rustfmt::skip]
const T16_KNAPSACK_102G_MAC_SCHEDULE: [(MoeMatrixFormat, MoeMatrixFormat); 40] = {
    use MoeMatrixFormat::{T16K2 as K2, T16K3 as K3};
    [
        (K3, K3), (K3, K3), (K3, K3), (K3, K3), (K2, K3), (K3, K3), (K3, K3), (K3, K3), (K3, K3), (K3, K3),
        (K3, K3), (K3, K3), (K3, K3), (K3, K3), (K3, K3), (K2, K3), (K3, K3), (K3, K3), (K3, K3), (K2, K3),
        (K2, K3), (K2, K3), (K3, K3), (K2, K3), (K3, K3), (K3, K3), (K3, K3), (K3, K3), (K2, K3), (K2, K3),
        (K2, K3), (K2, K3), (K2, K3), (K2, K3), (K2, K3), (K3, K3), (K3, K3), (K2, K3), (K3, K3), (K3, K3),
    ]
};

#[rustfmt::skip]
const T16_KNAPSACK_92G_PRO_SCHEDULE: [(MoeMatrixFormat, MoeMatrixFormat); 40] = {
    use MoeMatrixFormat::{T16K2 as K2, T16K3 as K3};
    [
        (K2, K2), (K2, K2), (K2, K2), (K2, K3), (K2, K3), (K3, K3), (K3, K3), (K3, K3), (K3, K3), (K3, K3),
        (K2, K3), (K3, K3), (K2, K3), (K2, K3), (K3, K3), (K2, K2), (K3, K3), (K3, K3), (K3, K3), (K2, K2),
        (K2, K2), (K2, K3), (K2, K3), (K2, K3), (K3, K3), (K3, K3), (K2, K3), (K2, K3), (K2, K3), (K2, K2),
        (K2, K2), (K2, K2), (K2, K2), (K2, K3), (K2, K2), (K2, K3), (K3, K3), (K2, K2), (K2, K3), (K3, K3),
    ]
};

#[rustfmt::skip]
const T16_KNAPSACK_124G_SCHEDULE: [(MoeMatrixFormat, MoeMatrixFormat); 40] = {
    use MoeMatrixFormat::{T16K3 as K3, T16K4 as K4, T16K5 as K5};
    [
        (K3, K3), (K3, K3), (K3, K3), (K3, K3), (K3, K3), (K3, K4), (K4, K4), (K3, K4), (K3, K4), (K3, K4),
        (K3, K4), (K3, K4), (K3, K4), (K3, K3), (K3, K4), (K3, K3), (K4, K4), (K4, K5), (K4, K4), (K3, K3),
        (K3, K3), (K3, K3), (K3, K4), (K3, K3), (K3, K4), (K3, K4), (K3, K3), (K3, K4), (K3, K3), (K3, K3),
        (K3, K3), (K3, K3), (K3, K3), (K3, K3), (K3, K3), (K3, K4), (K5, K5), (K3, K3), (K3, K4), (K3, K4),
    ]
};

#[rustfmt::skip]
const T16_KNAPSACK_137G_SCHEDULE: [(MoeMatrixFormat, MoeMatrixFormat); 40] = {
    use MoeMatrixFormat::{T16K3 as K3, T16K4 as K4, T16K5 as K5};
    [
        (K3, K3), (K3, K3), (K3, K3), (K3, K4), (K3, K4), (K4, K5), (K4, K5), (K4, K5), (K4, K4), (K4, K4),
        (K4, K4), (K4, K5), (K4, K4), (K3, K4), (K4, K5), (K3, K3), (K4, K5), (K5, K5), (K4, K5), (K3, K3),
        (K3, K4), (K3, K4), (K3, K4), (K3, K4), (K4, K5), (K4, K5), (K3, K4), (K4, K4), (K3, K4), (K3, K4),
        (K3, K4), (K3, K3), (K3, K3), (K3, K4), (K3, K3), (K4, K4), (K5, K5), (K3, K3), (K3, K4), (K4, K5),
    ]
};

#[rustfmt::skip]
const T16_KNAPSACK_167G_SCHEDULE: [(MoeMatrixFormat, MoeMatrixFormat); 40] = {
    use MoeMatrixFormat::{T16K3 as K3, T16K4 as K4, T16K5 as K5, T16K6 as K6};
    [
        (K3, K3), (K3, K3), (K3, K4), (K4, K5), (K4, K5), (K5, K6), (K5, K6), (K5, K6), (K5, K6), (K5, K6),
        (K5, K5), (K5, K6), (K5, K5), (K4, K5), (K5, K6), (K3, K4), (K5, K6), (K6, K6), (K5, K6), (K4, K4),
        (K4, K5), (K4, K5), (K5, K5), (K4, K5), (K5, K6), (K5, K6), (K5, K5), (K5, K5), (K4, K5), (K4, K5),
        (K4, K5), (K4, K4), (K4, K5), (K4, K5), (K4, K5), (K4, K6), (K6, K6), (K3, K4), (K4, K5), (K4, K6),
    ]
};

impl Dsv41PackRecipe {
    /// Whether this recipe also quantizes dense FP8-B32 matrices to NVFP4.
    #[must_use]
    pub const fn quantizes_dense_nvfp4(self) -> bool {
        matches!(
            self,
            Self::Spark2xDenseNvfp4
                | Self::Spark1x2Bpw
                | Self::Spark1xExtreme
                | Self::Qtip120GibAsym
                | Self::T16Knapsack102GMacV2
                | Self::T16Knapsack102GMacV3
                | Self::T16Knapsack102GMacS12V2
        )
    }

    /// Log2 scale group size (`8` = g256 for AbsVQ/QTIP/T16 recipes, `4` = block-16 for NVFP4).
    #[must_use]
    pub const fn group_shift(self) -> u32 {
        match self {
            Self::Nvfp4 => 4,
            _ => 8,
        }
    }

    const fn default_t16_codebook_const(self) -> T16Codebook {
        match self {
            Self::T16Knapsack102GMacS12V2
            | Self::T16Knapsack120GS12
            | Self::T16Knapsack92GProS12 => T16Codebook::GaussS12,
            _ => T16Codebook::BatesS10,
        }
    }

    const fn default_ue4m4_scales_const(self) -> bool {
        matches!(
            self,
            Self::T16Knapsack102GMacV3
                | Self::T16Knapsack102GMacS12V2
                | Self::T16Knapsack120GS12
                | Self::T16Knapsack92GProS12
        )
    }

    const fn default_int8_embed_const(self) -> bool {
        matches!(
            self,
            Self::T16Knapsack102GMacV3 | Self::T16Knapsack102GMacS12V2
        )
    }

    /// Returns `(w1_fmt, w3_fmt, w2_fmt)` for decoder layer `layer_id` out of `num_hidden_layers`.
    #[must_use]
    pub const fn layer_formats_for_layer(
        self,
        layer_id: usize,
        num_hidden_layers: usize,
    ) -> (MoeMatrixFormat, MoeMatrixFormat, MoeMatrixFormat) {
        use MoeMatrixFormat as F;
        let idx = if layer_id < 40 { layer_id } else { 39 };
        let (w13, w2) = match self {
            Self::Spark2x3Bpw => (F::AbsVq4d256, F::AbsVq4d256),
            Self::Spark2x29Bpw => (F::AbsVq4096, F::AbsVq4d256),
            Self::Spark2xW2Nvfp4 => (F::AbsVq4096, F::Nvfp4),
            Self::Spark2xBackHeavy | Self::Spark2xDenseNvfp4 => {
                if layer_id < num_hidden_layers / 2 {
                    (F::AbsVq4096, F::AbsVq4d256)
                } else {
                    (F::AbsVq4d256, F::Nvfp4)
                }
            }
            Self::Spark2xHeavy26Bpw => {
                if layer_id < num_hidden_layers / 2 {
                    (F::AbsVq4096, F::AbsVq4d256)
                } else {
                    (F::AbsVq4096, F::Nvfp4)
                }
            }
            Self::Spark2x24BpwAsym => (F::AbsVq8d256, F::AbsVq4d256),
            Self::Spark1x2Bpw => (F::AbsVq8d256, F::AbsVq8d256),
            Self::Spark1xExtreme => (F::AbsVq8d16, F::AbsVq8d256),
            Self::Qtip256Bpw => (F::QtipV2K5, F::QtipV2K5),
            Self::Qtip206Bpw => (F::QtipV2K4, F::QtipV2K4),
            Self::Qtip156Bpw => (F::QtipV2K3, F::QtipV2K3),
            Self::Qtip168GibAsym => (F::QtipV2K4, F::AbsVq4d256),
            Self::Qtip138GibAsym => (F::QtipV2K3, F::QtipV2K5),
            Self::Qtip120GibAsym => (F::QtipV2K3, F::QtipV2K4),
            Self::Qtip306Bpw => (F::QtipV2K6, F::QtipV2K6),
            Self::Qtip356Bpw => (F::QtipV2K7, F::QtipV2K7),
            Self::Qtip225GibAsym => (F::QtipV2K6, F::QtipV2K7),
            Self::T16106Bpw => (F::T16K2, F::T16K2),
            Self::T16156Bpw | Self::T16Knapsack102GMacV3 => (F::T16K3, F::T16K3),
            Self::T16206Bpw => (F::T16K4, F::T16K4),
            Self::T16256Bpw => (F::T16K5, F::T16K5),
            Self::T16306Bpw => (F::T16K6, F::T16K6),
            Self::T16356Bpw => (F::T16K7, F::T16K7),
            Self::T16406Bpw => (F::T16K8, F::T16K8),
            Self::T16225GibAsym => (F::T16K6, F::T16K7),
            Self::T16Knapsack102GMacS12V2 => (
                F::T16K3,
                if matches!(layer_id, 6 | 11 | 16 | 17 | 18 | 36) {
                    F::T16K4
                } else {
                    F::T16K3
                },
            ),
            Self::T16Knapsack120GS12 => {
                let (a, mut b) = T16_KNAPSACK_124G_SCHEDULE[idx];
                if matches!(layer_id, 4 | 13 | 15 | 19 | 20 | 21 | 23) {
                    b = F::T16K4;
                }
                (a, b)
            }
            Self::T16Knapsack102GMac => T16_KNAPSACK_102G_MAC_SCHEDULE[idx],
            Self::T16Knapsack102GMacV2 => (
                if matches!(layer_id, 28..=34 | 37) {
                    F::T16K2
                } else {
                    F::T16K3
                },
                F::T16K3,
            ),
            Self::T16Knapsack92GProS12 => {
                let (a, mut b) = T16_KNAPSACK_92G_PRO_SCHEDULE[idx];
                if matches!(layer_id, 0 | 1 | 2 | 15 | 19 | 20 | 37) {
                    b = F::T16K3;
                }
                (a, b)
            }
            Self::T16Knapsack92GPro => T16_KNAPSACK_92G_PRO_SCHEDULE[idx],
            Self::T16Knapsack124G => T16_KNAPSACK_124G_SCHEDULE[idx],
            Self::T16Knapsack137G => T16_KNAPSACK_137G_SCHEDULE[idx],
            Self::T16Knapsack167G => T16_KNAPSACK_167G_SCHEDULE[idx],
            Self::Nvfp4 => (F::Nvfp4, F::Nvfp4),
        };
        (w13, w13, w2)
    }
}

/// Options controlling [`super::pack_dsv41_checkpoint`].
#[derive(Debug, Clone)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "independent CLI packer feature toggles"
)]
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
    /// `T16` trellis codebook variant (`BatesS10`, `GaussS10`, or `GaussS12`).
    pub t16_codebook: T16Codebook,
    /// Emit 1-byte `UE4M4` (`U8`) `T16` chunk scales instead of `F16` (`-1.98 GiB`, `-0.003 dB`).
    pub t16_ue4m4_scales: bool,
    /// Quantize `embed.weight` from `BF16` to rowwise symmetric `INT8` (`-0.61 GiB`).
    pub int8_embed: bool,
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
            t16_codebook: recipe.default_t16_codebook_const(),
            t16_ue4m4_scales: recipe.default_ue4m4_scales_const(),
            int8_embed: recipe.default_int8_embed_const(),
        }
    }

    /// Creates options for a pipeline stage `[start_layer, end_layer)`.
    #[must_use]
    pub const fn for_stage(recipe: Dsv41PackRecipe, start_layer: usize, end_layer: usize) -> Self {
        let mut opts = Self::full(recipe);
        opts.stage = Some((start_layer, end_layer));
        opts.include_vision = start_layer == 0;
        opts
    }

    /// Selects the `T16` trellis codebook variant (`BatesS10`, `GaussS10`, or `GaussS12`).
    #[must_use]
    pub const fn with_t16_codebook(mut self, cb: T16Codebook) -> Self {
        self.t16_codebook = cb;
        self
    }

    /// Enables or disables 1-byte `UE4M4` (`U8`) `T16` chunk scales.
    #[must_use]
    pub const fn with_t16_ue4m4_scales(mut self, enabled: bool) -> Self {
        self.t16_ue4m4_scales = enabled;
        self
    }

    /// Enables or disables rowwise `INT8` quantization for `embed.weight`.
    #[must_use]
    pub const fn with_int8_embed(mut self, enabled: bool) -> Self {
        self.int8_embed = enabled;
        self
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

/// Summary returned by [`super::pack_dsv41_checkpoint`].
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

impl crate::t16_pack::QuantPackRecipe for Dsv41PackRecipe {
    fn recipe_name(&self) -> &str {
        self.as_str()
    }

    fn group_shift(&self) -> u32 {
        (*self).group_shift()
    }

    fn layer_plan(&self, layer_idx: usize, num_layers: usize) -> crate::t16_pack::LayerQuantPlan {
        let (w1, w3, w2) = self.layer_formats_for_layer(layer_idx, num_layers);
        let is_mac_v23 = matches!(
            self,
            Self::T16Knapsack102GMacV2 | Self::T16Knapsack102GMacV3 | Self::T16Knapsack102GMacS12V2
        );
        let quantize_dense_nvfp4 = self.quantizes_dense_nvfp4()
            && !(is_mac_v23 && (layer_idx == 0 || layer_idx == 1 || layer_idx + 1 == num_layers));
        crate::t16_pack::LayerQuantPlan {
            gate: w1,
            up: w3,
            down: w2,
            group_shift: (*self).group_shift(),
            t16_codebook: self.default_t16_codebook(),
            ue4m4_scales: self.default_ue4m4_scales(),
            quantize_dense_nvfp4,
        }
    }

    fn default_t16_codebook(&self) -> T16Codebook {
        self.default_t16_codebook_const()
    }

    fn default_ue4m4_scales(&self) -> bool {
        self.default_ue4m4_scales_const()
    }

    fn default_int8_embed(&self) -> bool {
        self.default_int8_embed_const()
    }
}
