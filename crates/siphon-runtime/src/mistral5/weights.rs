//! Mistral 5 (`NemoChonk`) CUDA weight loading backed by [`crate::mistral5_loader`].

use std::{path::Path, sync::Arc, time::Instant};

use anyhow::Result;
use cudarc::driver::{CudaSlice, CudaStream};
use siphon::Mistral5Config;

pub use crate::mistral5_types::Mistral5DensePrecision;
#[cfg(test)]
pub(crate) use crate::mistral5_types::WideConnLogits;
use crate::{
    absvq::{Mistral5MoePrecision, SiphonQuantManifest},
    linear_weights::WeightMatrix as GenericWeightMatrix,
    mistral5_loader::{EmbedLoaded, load_mistral5_weights_generic},
    mistral5_types::{
        AbsVqCodebooks as GenericAbsVqCodebooks, BlockWeights as GenericBlockWeights,
        FfnWeights as GenericFfnWeights, Mistral5MtpWeights as GenericMistral5MtpWeights,
        MixerWeights as GenericMixerWeights, MoeFfnWeights as GenericMoeFfnWeights,
    },
};
#[cfg(test)]
use crate::{
    mistral5_loader::quantize_bf16_slices_to_mxfp8 as quantize_bf16_slices_to_mxfp8_generic,
    mistral5_types::{
        DenseFfnWeights as GenericDenseFfnWeights, DsaIndexerWeights as GenericDsaIndexerWeights,
        DsaWeights as GenericDsaWeights, GdpWeights as GenericGdpWeights,
    },
    weight_loader::load_absvq_codebooks,
};

pub(crate) type WeightMatrix = GenericWeightMatrix<CudaSlice<u8>>;
#[cfg(test)]
pub(crate) type GdpWeights = GenericGdpWeights<CudaSlice<u8>>;
#[cfg(test)]
pub(crate) type DsaIndexerWeights = GenericDsaIndexerWeights<CudaSlice<u8>>;
#[cfg(test)]
pub(crate) type DsaWeights = GenericDsaWeights<CudaSlice<u8>>;
pub(crate) type MixerWeights = GenericMixerWeights<CudaSlice<u8>>;
#[cfg(test)]
pub(crate) type DenseFfnWeights = GenericDenseFfnWeights<CudaSlice<u8>>;
pub(crate) type AbsVqCodebooks = GenericAbsVqCodebooks<CudaSlice<u8>>;
pub(crate) type MoeFfnWeights = GenericMoeFfnWeights<CudaSlice<u8>>;
pub(crate) type FfnWeights = GenericFfnWeights<CudaSlice<u8>>;
pub(crate) type BlockWeights = GenericBlockWeights<CudaSlice<u8>>;
pub(crate) type Mistral5MtpWeights = GenericMistral5MtpWeights<CudaSlice<u8>>;

pub(crate) enum EmbedStorage {
    Gpu(CudaSlice<u8>),
    Host(Vec<u8>),
}

#[cfg(test)]
pub(crate) fn upload_absvq_codebooks(stream: &Arc<CudaStream>) -> Result<AbsVqCodebooks> {
    load_absvq_codebooks(stream)
}

#[cfg(test)]
pub(crate) fn upload_bytes(stream: &Arc<CudaStream>, bytes: &[u8]) -> Result<CudaSlice<u8>> {
    // SAFETY: immediately overwritten by `memcpy_htod` over the full length.
    let mut dst = unsafe { stream.alloc::<u8>(bytes.len())? };
    stream.memcpy_htod(bytes, &mut dst)?;
    Ok(dst)
}

#[cfg(test)]
pub(crate) fn quantize_bf16_slices_to_mxfp8(
    stream: &Arc<CudaStream>,
    slices: &[(&[u8], usize)],
) -> Result<WeightMatrix> {
    quantize_bf16_slices_to_mxfp8_generic(stream, slices)
}

/// Complete Mistral 5 (`NemoChonk`) weights resident in CUDA VRAM (with optional host-pinned embeddings).
pub struct Mistral5CudaWeights {
    pub(crate) embed_tokens: EmbedStorage,
    pub(crate) final_read_logit: [f32; 4],
    pub(crate) final_norm_w: CudaSlice<u8>,
    pub(crate) lm_head: WeightMatrix,
    pub(crate) blocks: Vec<BlockWeights>,
    pub(crate) mtp: Option<Box<Mistral5MtpWeights>>,
    pub(crate) absvq_cbs: AbsVqCodebooks,
    pub(crate) moe_precision: Mistral5MoePrecision,
    pub(crate) total_bytes: usize,
    pub(crate) precision: Mistral5DensePrecision,
}

impl Mistral5CudaWeights {
    /// Total bytes allocated across all CUDA VRAM weight buffers.
    #[must_use]
    pub const fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    /// Active dense linear precision (`Bf16` or `Mxfp8`).
    #[must_use]
    pub const fn precision(&self) -> Mistral5DensePrecision {
        self.precision
    }

    /// Loads all text-decoder weights of a Mistral 5 checkpoint directory into CUDA VRAM.
    ///
    /// # Errors
    ///
    /// Returns an error if required checkpoint tensors are missing or CUDA allocation fails.
    pub fn load(
        stream: &Arc<CudaStream>,
        model_dir: impl AsRef<Path>,
        cfg: &Mistral5Config,
        precision: Mistral5DensePrecision,
    ) -> Result<Self> {
        Self::load_with_moe(
            stream,
            model_dir,
            cfg,
            precision,
            Mistral5MoePrecision::Mxfp4,
        )
    }

    /// Loads all text-decoder weights of a Mistral 5 checkpoint directory with explicit dense
    /// and routed MoE precisions.
    ///
    /// # Errors
    ///
    /// Returns an error if required checkpoint tensors are missing or CUDA allocation fails.
    pub fn load_with_moe(
        stream: &Arc<CudaStream>,
        model_dir: impl AsRef<Path>,
        cfg: &Mistral5Config,
        precision: Mistral5DensePrecision,
        moe_precision: Mistral5MoePrecision,
    ) -> Result<Self> {
        let t0 = Instant::now();
        let quant_manifest = SiphonQuantManifest::load_optional(model_dir.as_ref())?;
        let total_vram = stream.context().mem_get_info().map_or(0, |(_, tot)| tot);
        let use_host_embed = match std::env::var("SIPHON_HOST_EMBED").as_deref() {
            Ok("1" | "true" | "yes") => true,
            Ok("0" | "false" | "no") => false,
            _ => total_vram > 0 && total_vram <= 36 * 1024 * 1024 * 1024,
        };

        let loaded = load_mistral5_weights_generic(
            stream,
            model_dir.as_ref(),
            cfg,
            precision,
            moe_precision,
            quant_manifest.as_ref(),
            use_host_embed,
            None,
        )?;
        stream.synchronize()?;

        let embed_tokens = match loaded.embed_tokens {
            EmbedLoaded::Device(buf) => EmbedStorage::Gpu(buf),
            EmbedLoaded::Host(host) => EmbedStorage::Host(host),
        };
        #[expect(clippy::cast_precision_loss, reason = "display GiB")]
        let gib = loaded.total_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
        let mtp_tag = loaded
            .mtp
            .as_ref()
            .map_or_else(|| "off".to_owned(), |m| format!("depth={}", m.depth));
        let embed_tag = match &embed_tokens {
            EmbedStorage::Gpu(_) => "vram",
            EmbedStorage::Host(_) => "host",
        };
        eprintln!(
            "[mistral5-cuda] loaded {} blocks ({gib:.2} GiB VRAM, embed={embed_tag}, dense={:?}, moe={}, mtp={mtp_tag}) in {:.2}s",
            loaded.blocks.len(),
            loaded.precision,
            loaded.recipe_tag,
            t0.elapsed().as_secs_f64()
        );

        Ok(Self {
            embed_tokens,
            final_read_logit: loaded.final_read_logit,
            final_norm_w: loaded.final_norm_w,
            lm_head: loaded.lm_head,
            blocks: loaded.blocks,
            mtp: loaded.mtp,
            absvq_cbs: loaded.absvq_cbs,
            moe_precision: loaded.moe_precision,
            total_bytes: loaded.total_bytes,
            precision: loaded.precision,
        })
    }
}
