//! DeepSeek-V4.1 packing recipes, canonical knapsack bit-allocation schedules, options, and
//! `dsv41_quant.json` manifest types.

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

use anyhow::{Context as _, Result, bail, ensure};
use serde::{Deserialize, Serialize};

use crate::{absvq::MoeMatrixFormat, dsv41_ldlq::Dsv41LdlqConfig};

/// Manifest format identifier stored in `dsv41_quant.json`.
pub const DSV41_MANIFEST_FORMAT: &str = "siphon-dsv41-v1";
/// Manifest filename written into packed output directories.
pub const DSV41_MANIFEST_FILENAME: &str = "dsv41_quant.json";
/// Maximum bytes per non-layer output shard (embed/head/mtp/vision).
pub(super) const MAX_MISC_SHARD_BYTES: usize = 4_500_000_000;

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
    /// Mac-128G v3 zero-paging `T16` + `UE4M4` 1-byte scales + `INT8` embed schedule (**40/40
    /// layers at full `K3/K3/K3` — ZERO `K2` layers!**; `top6` dense in ModelOpt `NVFP4` on
    /// `L2..38`, `L0, L1, L39` dense in FP8, native `NVFP4` `lm_head` + `DSpark` dense, `UE4M4`
    /// 1-byte `T16` scales saving `1.98 GiB`, and `INT8` `embed.weight` saving `0.61 GiB` =
    /// `~103.7 GiB` wired GPU RAM, `~3.8 GiB` under macOS default `107.52 GiB` limit).
    #[serde(rename = "t16-102g-mac-v3")]
    T16Knapsack102GMacV3,
    /// Mac-128G S=12 v2 zero-paging flagship (`40/40` `K=3` + top-6 highest-sensitivity `W2`
    /// layers `L6, L11, L16, L17, L18, L36` upgraded to `K=4`, 4,096-state `S=12` Gaussian iCDF
    /// trellis, `UE4M4` 1-byte scales, `INT8` embed, `L2..38` NVFP4 dense, native NVFP4
    /// `lm_head` + `DSpark` dense = `~105.7 GiB` wired GPU RAM, leaving `~1.8 GiB` under stock
    /// macOS `107.52 GiB` cap for full 1M+ context with `index_k_i8`).
    #[serde(rename = "t16-102g-mac-s12-v2")]
    T16Knapsack102GMacS12V2,
    /// RTX 5090 + 128 GiB DDR5 hybrid `S=12` Gaussian flagship (`t16-124g-knapsack` upgraded with
    /// 4,096-state `S=12` Gaussian iCDF trellis, `UE4M4` 1-byte scales reclaiming `~1.98 GiB`,
    /// and 7 additional `W2` layers `L4, L13, L15, L19, L20, L21, L23` upgraded `K3 -> K4`
    /// = `~120.7 GiB` total including `T16-K3` `S=12` `DSpark`).
    #[serde(rename = "t16-120g-s12")]
    T16Knapsack120GS12,
    /// Single-96GB-GPU (`RTX PRO 6000 Blackwell`) pure-VRAM `S=12` Gaussian flagship (`t16-92g-pro`
    /// upgraded with 4,096-state `S=12` Gaussian iCDF trellis, `UE4M4` 1-byte scales reclaiming
    /// `~1.98 GiB`, and 7 `W2=K2` layers `L0, L1, L2, L15, L19, L20, L37` upgraded `K2 -> K3`
    /// = `~91.9 GiB` VRAM total including `T16-K3` `S=12` `DSpark`).
    #[serde(rename = "t16-92g-pro-s12")]
    T16Knapsack92GProS12,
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
            "t16-102g-mac-v3" | "t16-102g-v3" => Ok(Self::T16Knapsack102GMacV3),
            "t16-102g-mac-s12-v2" | "t16-102g-v4" => Ok(Self::T16Knapsack102GMacS12V2),
            "t16-120g-s12" => Ok(Self::T16Knapsack120GS12),
            "t16-92g-pro-s12" | "t16-92g-s12" => Ok(Self::T16Knapsack92GProS12),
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
            Self::T16Knapsack102GMacV3 => "t16-102g-mac-v3",
            Self::T16Knapsack102GMacS12V2 => "t16-102g-mac-s12-v2",
            Self::T16Knapsack120GS12 => "t16-120g-s12",
            Self::T16Knapsack92GProS12 => "t16-92g-pro-s12",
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
                | Self::T16Knapsack102GMacV3
                | Self::T16Knapsack102GMacS12V2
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
            | Self::T16Knapsack102GMacV3
            | Self::T16Knapsack102GMacS12V2
            | Self::T16Knapsack120GS12
            | Self::T16Knapsack92GProS12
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
            Self::T16156Bpw | Self::T16Knapsack102GMacV3 => (
                MoeMatrixFormat::T16K3,
                MoeMatrixFormat::T16K3,
                MoeMatrixFormat::T16K3,
            ),
            Self::T16Knapsack102GMacS12V2 => {
                let w2 = if matches!(layer_id, 6 | 11 | 16 | 17 | 18 | 36) {
                    MoeMatrixFormat::T16K4
                } else {
                    MoeMatrixFormat::T16K3
                };
                (MoeMatrixFormat::T16K3, MoeMatrixFormat::T16K3, w2)
            }
            Self::T16Knapsack120GS12 => {
                let idx = if layer_id < 40 { layer_id } else { 39 };
                let (w13, mut w2) = T16_KNAPSACK_124G_SCHEDULE[idx];
                if matches!(layer_id, 4 | 13 | 15 | 19 | 20 | 21 | 23) {
                    w2 = MoeMatrixFormat::T16K4;
                }
                (w13, w13, w2)
            }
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
            Self::T16Knapsack92GProS12 => {
                let idx = if layer_id < 40 { layer_id } else { 39 };
                let (w13, mut w2) = T16_KNAPSACK_92G_PRO_SCHEDULE[idx];
                if matches!(layer_id, 0 | 1 | 2 | 15 | 19 | 20 | 37) {
                    w2 = MoeMatrixFormat::T16K3;
                }
                (w13, w13, w2)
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

/// Codebook / state-width variant for `T16` trellis layers recorded in `dsv41_quant.json`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum T16Codebook {
    /// Lookup-free `S=10` (1,024-state) Bates-2 byte-average codebook (`0 B` LUT, legacy default).
    #[default]
    #[serde(rename = "bates-s10")]
    BatesS10,
    /// `S=10` (1,024-state) 256-entry `INT8` Gaussian inverse-CDF codebook (`+0.20 dB` at K=3).
    #[serde(rename = "gauss-s10")]
    GaussS10,
    /// `S=12` (4,096-state) 256-entry `INT8` Gaussian inverse-CDF codebook (`+0.32 dB` at K=3).
    #[serde(rename = "gauss-s12")]
    GaussS12,
}

impl T16Codebook {
    /// Parses a CLI / JSON codebook name (`"bates-s10"`, `"gauss-s10"`, `"gauss-s12"`).
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "bates-s10" | "bates" | "s10" => Ok(Self::BatesS10),
            "gauss-s10" | "gaussian-s10" => Ok(Self::GaussS10),
            "gauss-s12" | "gaussian-s12" | "s12" => Ok(Self::GaussS12),
            other => bail!(
                "unknown T16 codebook `{other}` (expected `bates-s10`, `gauss-s10`, or `gauss-s12`)"
            ),
        }
    }

    /// Canonical string identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::BatesS10 => "bates-s10",
            Self::GaussS10 => "gauss-s10",
            Self::GaussS12 => "gauss-s12",
        }
    }

    /// Trellis state width in bits (`10` or `12`).
    #[must_use]
    pub const fn state_bits(self) -> u32 {
        match self {
            Self::BatesS10 | Self::GaussS10 => 10,
            Self::GaussS12 => 12,
        }
    }

    /// Bit-flag OR-ed into `group_shift` / `k_bits` for Laminar CUDA/Metal/CPU dispatch.
    #[must_use]
    pub const fn group_shift_flag(self) -> u32 {
        match self {
            Self::BatesS10 => 0,
            Self::GaussS10 => siphon_kernels::T16_GAUSS_S10_FLAG,
            Self::GaussS12 => siphon_kernels::T16_GAUSS_S12_FLAG,
        }
    }

    /// Resolves codebook from manifest metadata (100% backward-compatible with legacy manifests).
    #[must_use]
    pub const fn from_manifest(t16_codebook: Option<Self>, t16_state_bits: Option<u32>) -> Self {
        if let Some(cb) = t16_codebook {
            cb
        } else if matches!(t16_state_bits, Some(12)) {
            Self::GaussS12
        } else {
            Self::BatesS10
        }
    }
}

/// Options controlling [`pack_dsv41_checkpoint`].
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
        let is_mac_v3_plus = matches!(
            recipe,
            Dsv41PackRecipe::T16Knapsack102GMacV3 | Dsv41PackRecipe::T16Knapsack102GMacS12V2
        );
        let is_s12_default = matches!(
            recipe,
            Dsv41PackRecipe::T16Knapsack102GMacS12V2
                | Dsv41PackRecipe::T16Knapsack120GS12
                | Dsv41PackRecipe::T16Knapsack92GProS12
        );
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
            t16_codebook: if is_s12_default {
                T16Codebook::GaussS12
            } else {
                T16Codebook::BatesS10
            },
            t16_ue4m4_scales: is_mac_v3_plus || is_s12_default,
            int8_embed: is_mac_v3_plus,
        }
    }

    /// Creates options for a pipeline stage `[start_layer, end_layer)`.
    #[must_use]
    pub const fn for_stage(recipe: Dsv41PackRecipe, start_layer: usize, end_layer: usize) -> Self {
        let is_mac_v3_plus = matches!(
            recipe,
            Dsv41PackRecipe::T16Knapsack102GMacV3 | Dsv41PackRecipe::T16Knapsack102GMacS12V2
        );
        let is_s12_default = matches!(
            recipe,
            Dsv41PackRecipe::T16Knapsack102GMacS12V2
                | Dsv41PackRecipe::T16Knapsack120GS12
                | Dsv41PackRecipe::T16Knapsack92GProS12
        );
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
            t16_codebook: if is_s12_default {
                T16Codebook::GaussS12
            } else {
                T16Codebook::BatesS10
            },
            t16_ue4m4_scales: is_mac_v3_plus || is_s12_default,
            int8_embed: is_mac_v3_plus,
        }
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
    /// Optional per-layer `T16` codebook override (populated from manifest `t16_codebook` on load).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub t16_codebook: Option<T16Codebook>,
}

impl Dsv41LayerQuantSpec {
    /// Returns `group_shift` OR-ed with the `T16` codebook bit-flag (`T16_GAUSS_S10_FLAG` /
    /// `T16_GAUSS_S12_FLAG`) when `fmt` is a `T16` format.
    ///
    /// Note: 4,096-state `S=12` Gaussian Viterbi (`T16Codebook::GaussS12`) is emitted for
    /// `K=2, 3, 4`; higher bit-widths (`K >= 5`) are packed with `S=10` Gaussian
    /// (`T16Codebook::GaussS10`) and therefore resolve to `T16_GAUSS_S10_FLAG` at decode time.
    #[must_use]
    pub const fn effective_group_shift(&self, fmt: MoeMatrixFormat) -> u32 {
        let base = self.group_shift & 0x1FFF_FFFF;
        if fmt.is_t16() {
            let cb = match self.t16_codebook {
                Some(cb) => cb,
                None => T16Codebook::BatesS10,
            };
            let eff_cb = match (cb, fmt) {
                (
                    T16Codebook::GaussS12,
                    MoeMatrixFormat::T16K2 | MoeMatrixFormat::T16K3 | MoeMatrixFormat::T16K4,
                ) => T16Codebook::GaussS12,
                (T16Codebook::GaussS12, _) => T16Codebook::GaussS10,
                (other, _) => other,
            };
            base | eff_cb.group_shift_flag()
        } else {
            base
        }
    }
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
    /// `T16` trellis state bit-width (`10` or `12` when any layer uses `T16`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub t16_state_bits: Option<u32>,
    /// `T16` lookup-free LCG multiplier (`"0x9597"` when any layer uses `T16`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub t16_mul: Option<String>,
    /// `T16` codebook variant (`"bates-s10"`, `"gauss-s10"`, `"gauss-s12"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub t16_codebook: Option<T16Codebook>,
    /// MSE-shrinkage output-gain correction mode applied during packing (e.g. `"data-free-var"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_gain_correction: Option<String>,
}

impl Dsv41QuantManifest {
    /// Resolved default `T16` codebook for this manifest.
    #[must_use]
    pub const fn resolved_t16_codebook(&self) -> T16Codebook {
        T16Codebook::from_manifest(self.t16_codebook, self.t16_state_bits)
    }

    /// Loads `dsv41_quant.json` from `model_dir` (local or `http://...`), returning `Ok(None)` if absent.
    pub fn load_optional(model_dir: &Path) -> Result<Option<Self>> {
        let Some(bytes) =
            crate::dsv41::remote_shards::read_file_or_http(model_dir, DSV41_MANIFEST_FILENAME)?
        else {
            return Ok(None);
        };
        let text = String::from_utf8(bytes).context("dsv41_quant.json is not valid UTF-8")?;
        let mut parsed: Self = serde_json::from_str(&text).context("parsing dsv41_quant.json")?;
        ensure!(
            parsed.format == DSV41_MANIFEST_FORMAT,
            "unsupported dsv41 manifest format `{}` (expected `{DSV41_MANIFEST_FORMAT}`)",
            parsed.format
        );
        let default_cb = parsed.resolved_t16_codebook();
        if default_cb != T16Codebook::BatesS10 {
            for spec in parsed
                .layers
                .values_mut()
                .chain(parsed.mtp_layers.values_mut())
            {
                if spec.t16_codebook.is_none() {
                    spec.t16_codebook = Some(default_cb);
                }
            }
        }
        Ok(Some(parsed))
    }

    /// Loads and parses `dsv41_quant.json` from `model_dir`.
    pub fn load(model_dir: &Path) -> Result<Self> {
        Self::load_optional(model_dir)?.ok_or_else(|| {
            anyhow::anyhow!(
                "missing {} in {}",
                DSV41_MANIFEST_FILENAME,
                model_dir.display()
            )
        })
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
