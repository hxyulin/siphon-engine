//! CPU image preprocessing, grid math, and vision configuration for Meta Muse Glimmer 1.5
//! (`MuseGlimmerImageProcessor` + `MuseGlimmerVisionConfig`).
//!
//! Matches Hugging Face `transformers` (`src/transformers/models/muse_glimmer/`):
//! - Aspect-ratio-preserving [`smart_resize`] to multiples of `patch_size * merge_size` (`28` px)
//!   under `max_image_tokens` (`4096`) and the caller's `max_pixels` cap.
//! - Lanczos-3 resampling (`PILImageResampling.LANCZOS = 1`), EXIF-aware RGB decode,
//!   normalization `(x / 255 - 0.5) / 0.5`.
//! - Temporal-2 patch packing in raster `(grid_h, grid_w)` order with per-patch layout
//!   `(temporal=2, channel=3, py=14, px=14)` (`1176` floats per raw patch).
//! - Precomputed helpers for half-pixel bilinear position-table interpolation (`32x32`),
//!   `32x32`-patch window-attention permutation, and 2D axial RoPE frequencies (`pos.flip(-1) + 1`).

use std::{fs, path::Path};

use anyhow::{Context as _, ensure};
use image::{RgbImage, imageops::FilterType};
use serde_json::Value;

use crate::vision::{PreparedImage, decode_rgb_plain, hash_bytes};

/// Default `<|image_start|>` token ID in Muse Glimmer 1.5 checkpoints.
pub const DEFAULT_IMAGE_START_TOKEN_ID: u32 = 200_080;
/// Default `<|image_end|>` token ID in Muse Glimmer 1.5 checkpoints.
pub const DEFAULT_IMAGE_END_TOKEN_ID: u32 = 200_081;
/// Default `<|patch|>` image placeholder token ID in Muse Glimmer 1.5 checkpoints.
pub const DEFAULT_IMAGE_TOKEN_ID: u32 = 200_092;
/// Default `<|video|>` video placeholder token ID in Muse Glimmer 1.5 checkpoints.
pub const DEFAULT_VIDEO_TOKEN_ID: u32 = 200_091;

/// RGB channel count expected by the vision encoder.
const CHANNELS: usize = 3;

/// Parsed Muse Glimmer 1.5 vision encoder, adapter, and image-processor configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct MuseGlimmerVisionConfig {
    /// Vision encoder residual width (`1536`).
    pub hidden_size: usize,
    /// Vision MLP hidden width (`8960`).
    pub intermediate_size: usize,
    /// Number of ViT encoder layers (`50`).
    pub num_hidden_layers: usize,
    /// Number of attention heads per ViT layer (`16`).
    pub num_attention_heads: usize,
    /// Per-head dimension (`hidden_size / num_attention_heads = 96`).
    pub head_dim: usize,
    /// Spatial patch size in pixels (`14`).
    pub patch_size: usize,
    /// Temporal patch size (`2`; still images duplicate the single frame across `t = 0, 1`).
    pub patch_temporal: usize,
    /// Spatial merge factor applied after `ln_post` (`2`, yielding `2x2` = 4 patches per token).
    pub merge_size: usize,
    /// Learned 2D position-embedding table height (`32`).
    pub pos_emb_height: usize,
    /// Learned 2D position-embedding table width (`32`).
    pub pos_emb_width: usize,
    /// Learned position-embedding entry count (`1024 = 32 * 32`).
    pub max_position_embeddings: usize,
    /// LayerNorm epsilon used in `ln_pre`, `norm1`, `norm2`, and `ln_post` (`1e-5`).
    pub layer_norm_eps: f32,
    /// Base frequency for 2D axial vision RoPE (`10000.0`).
    pub rope_theta: f32,
    /// Checkpoint `use_ij_pos_encoding` flag (`true`).
    pub use_ij_pos_encoding: bool,
    /// Per-layer attention mode: `true` for `full_attention`, `false` for `window_attention`.
    pub is_full_attention: Vec<bool>,
    /// Merged vision hidden width entering `vision_adapter.fc1` (`6144 = 1536 * 2 * 2`).
    pub out_hidden_size: usize,
    /// Intermediate width of `vision_adapter` (`4096`).
    pub projector_hidden_size: usize,
    /// Text decoder hidden width emitted by `vision_projection` (`6656`).
    pub text_hidden_size: usize,
    /// Weightless RMSNorm epsilon (`perception_emb_norm`, matches `text_config.rms_norm_eps = 1e-5`).
    pub perception_norm_eps: f32,
    /// Maximum merged image tokens allowed per image (`4096`).
    pub max_image_tokens: usize,
    /// Pixel rescale factor (`1.0 / 255.0`).
    pub rescale_factor: f32,
    /// Per-channel normalization mean (`[0.5, 0.5, 0.5]`).
    pub image_mean: [f32; 3],
    /// Per-channel normalization std (`[0.5, 0.5, 0.5]`).
    pub image_std: [f32; 3],
    /// PIL resampling code from `processor_config.json` (`1` = Lanczos).
    pub resample: u32,
    /// `<|image_start|>` token ID (`200080`).
    pub image_start_token_id: u32,
    /// `<|image_end|>` token ID (`200081`).
    pub image_end_token_id: u32,
    /// `<|patch|>` token ID (`200092`).
    pub image_token_id: u32,
    /// `<|video|>` token ID (`200091`).
    pub video_token_id: u32,
    /// Effective maximum pixel budget enforced by [`prepare_muse_glimmer_image`].
    pub max_pixels: usize,
}

impl MuseGlimmerVisionConfig {
    /// Loads vision and image-processor settings from a Muse Glimmer checkpoint directory.
    ///
    /// Reads `config.json` (required) plus `processor_config.json` and `tokenizer.json` /
    /// `tokenizer_config.json` (optional; defaults match the released Muse Glimmer 1.5 package).
    pub fn load(model_dir: impl AsRef<Path>) -> anyhow::Result<Self> {
        let dir = model_dir.as_ref();
        let config_path = dir.join("config.json");
        let config_text = fs::read_to_string(&config_path)
            .with_context(|| format!("reading {}", config_path.display()))?;

        let proc_path = dir.join("processor_config.json");
        let proc_text = if proc_path.exists() {
            Some(
                fs::read_to_string(&proc_path)
                    .with_context(|| format!("reading {}", proc_path.display()))?,
            )
        } else {
            None
        };

        let tok_cfg_path = dir.join("tokenizer_config.json");
        let tok_json_path = dir.join("tokenizer.json");
        let tok_text = if tok_cfg_path.exists() {
            fs::read_to_string(&tok_cfg_path).ok()
        } else if tok_json_path.exists() {
            fs::read_to_string(&tok_json_path).ok()
        } else {
            None
        };

        // Also check tokenizer.json for added_tokens if tokenizer_config.json lacks numeric ids.
        let tok_json_text = if tok_json_path.exists() {
            fs::read_to_string(&tok_json_path).ok()
        } else {
            None
        };

        Self::from_json_parts(
            &config_text,
            proc_text.as_deref(),
            tok_text.as_deref(),
            tok_json_text.as_deref(),
        )
        .with_context(|| format!("parsing Muse Glimmer vision config from {}", dir.display()))
    }

    /// Parses vision configuration from JSON strings (`config.json`, optional
    /// `processor_config.json`, optional `tokenizer_config.json`).
    pub fn from_json_str(
        config_json: &str,
        processor_json: Option<&str>,
        tokenizer_json: Option<&str>,
    ) -> anyhow::Result<Self> {
        Self::from_json_parts(config_json, processor_json, tokenizer_json, tokenizer_json)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "parses and cross-validates config.json, processor_config.json, and tokenizer JSON"
    )]
    fn from_json_parts(
        config_json: &str,
        processor_json: Option<&str>,
        tokenizer_config_json: Option<&str>,
        tokenizer_json: Option<&str>,
    ) -> anyhow::Result<Self> {
        let root: Value = serde_json::from_str(config_json).context("parsing config.json")?;
        let vc = root
            .get("vision_config")
            .context("config.json missing vision_config")?;
        let tc = root.get("text_config").unwrap_or(&root);

        let hidden_size = get_usize(vc, "hidden_size", 1536);
        let intermediate_size = get_usize(vc, "intermediate_size", 8960);
        let num_hidden_layers = get_usize(vc, "num_hidden_layers", 50);
        let num_attention_heads = get_usize(vc, "num_attention_heads", 16);
        ensure!(
            num_attention_heads > 0 && hidden_size.is_multiple_of(num_attention_heads),
            "vision hidden_size ({hidden_size}) must be divisible by num_attention_heads ({num_attention_heads})"
        );
        let head_dim = hidden_size / num_attention_heads;
        ensure!(
            head_dim.is_multiple_of(4),
            "vision head_dim ({head_dim}) must be divisible by 4 for 2D axial RoPE"
        );

        let patch_size = get_usize(vc, "patch_size", 14);
        let patch_temporal = get_usize(vc, "patch_temporal", 2);
        let merge_size = get_usize(vc, "merge_size", 2);
        let pos_emb_height = get_usize(vc, "pos_emb_height", 32);
        let pos_emb_width = get_usize(vc, "pos_emb_width", 32);
        ensure!(
            pos_emb_height == pos_emb_width && pos_emb_height > 0,
            "Muse Glimmer vision expects square pos_emb grid, got {pos_emb_height}x{pos_emb_width}"
        );
        let max_position_embeddings = get_usize(
            vc,
            "max_position_embeddings",
            pos_emb_height * pos_emb_width,
        );
        let layer_norm_eps = get_f32(vc, "layer_norm_eps", 1e-5);
        let rope_theta = vc
            .get("rope_parameters")
            .and_then(|rp| rp.get("rope_theta"))
            .and_then(Value::as_f64)
            .or_else(|| vc.get("rope_theta").and_then(Value::as_f64))
            .map_or(10_000.0, |v| v as f32);
        let use_ij_pos_encoding = vc
            .get("use_ij_pos_encoding")
            .and_then(Value::as_bool)
            .unwrap_or(true);

        let is_full_attention: Vec<bool> =
            if let Some(arr) = vc.get("layer_types").and_then(Value::as_array) {
                arr.iter()
                    .map(|v| v.as_str() == Some("full_attention"))
                    .collect()
            } else {
                (0..num_hidden_layers)
                    .map(|i| (i + 1).is_multiple_of(4) || i + 1 == num_hidden_layers)
                    .collect()
            };
        ensure!(
            is_full_attention.len() == num_hidden_layers,
            "vision layer_types len ({}) != num_hidden_layers ({num_hidden_layers})",
            is_full_attention.len()
        );

        let out_hidden_size = get_usize(
            &root,
            "out_hidden_size",
            hidden_size * merge_size * merge_size,
        );
        let projector_hidden_size = get_usize(&root, "projector_hidden_size", 4096);
        let text_hidden_size = get_usize(tc, "hidden_size", 6656);
        let perception_norm_eps = get_f32(tc, "rms_norm_eps", 1e-5);

        let mut max_image_tokens = 4096usize;
        let mut rescale_factor = 1.0_f32 / 255.0_f32;
        let mut image_mean = [0.5_f32; 3];
        let mut image_std = [0.5_f32; 3];
        let mut resample = 1u32;
        let mut proc_patch_size = patch_size;
        let mut proc_temporal = patch_temporal;
        let mut proc_merge = merge_size;

        if let Some(p_str) = processor_json {
            let p_root: Value =
                serde_json::from_str(p_str).context("parsing processor_config.json")?;
            let ip = p_root.get("image_processor").unwrap_or(&p_root);
            max_image_tokens = get_usize(ip, "max_image_tokens", max_image_tokens);
            rescale_factor = get_f32(ip, "rescale_factor", rescale_factor);
            image_mean = get_rgb_f32(ip, "image_mean", image_mean);
            image_std = get_rgb_f32(ip, "image_std", image_std);
            resample = get_u32(ip, "resample", resample);
            proc_patch_size = get_usize(ip, "patch_size", proc_patch_size);
            proc_temporal = get_usize(ip, "temporal_patch_size", proc_temporal);
            proc_merge = get_usize(ip, "merge_size", proc_merge);
        }

        ensure!(
            proc_patch_size == patch_size
                && proc_temporal == patch_temporal
                && proc_merge == merge_size,
            "processor_config.json ({proc_patch_size}/{proc_temporal}/{proc_merge}) \
             mismatches vision_config ({patch_size}/{patch_temporal}/{merge_size})"
        );
        ensure!(
            image_std.iter().all(|&s| s > 0.0 && s.is_finite()),
            "image_std must be positive and finite"
        );

        let lookup_tok = |name: &str| -> Option<u32> {
            tokenizer_config_json
                .and_then(|s| find_token_id_in_json(s, name))
                .or_else(|| tokenizer_json.and_then(|s| find_token_id_in_json(s, name)))
        };

        let image_token_id = get_u32(
            &root,
            "image_token_id",
            lookup_tok("<|patch|>").unwrap_or(DEFAULT_IMAGE_TOKEN_ID),
        );
        let video_token_id = get_u32(
            &root,
            "video_token_id",
            lookup_tok("<|video|>").unwrap_or(DEFAULT_VIDEO_TOKEN_ID),
        );
        let image_start_token_id =
            lookup_tok("<|image_start|>").unwrap_or(DEFAULT_IMAGE_START_TOKEN_ID);
        let image_end_token_id = lookup_tok("<|image_end|>").unwrap_or(DEFAULT_IMAGE_END_TOKEN_ID);

        let token_side = patch_size * merge_size;
        let max_pixels = max_image_tokens.saturating_mul(token_side * token_side);

        Ok(Self {
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            head_dim,
            patch_size,
            patch_temporal,
            merge_size,
            pos_emb_height,
            pos_emb_width,
            max_position_embeddings,
            layer_norm_eps,
            rope_theta,
            use_ij_pos_encoding,
            is_full_attention,
            out_hidden_size,
            projector_hidden_size,
            text_hidden_size,
            perception_norm_eps,
            max_image_tokens,
            rescale_factor,
            image_mean,
            image_std,
            resample,
            image_start_token_id,
            image_end_token_id,
            image_token_id,
            video_token_id,
            max_pixels,
        })
    }

    /// Returns a copy with `max_pixels` clamped to `[token_size()^2, max_image_tokens * token_size()^2]`.
    #[must_use]
    pub fn with_max_pixels(mut self, max_pixels: usize) -> Self {
        let token_area = self.token_size() * self.token_size();
        let cap = self.max_image_tokens.saturating_mul(token_area);
        self.max_pixels = max_pixels.min(cap).max(token_area);
        self
    }

    /// Side length in pixels of one merged visual token (`patch_size * merge_size = 28`).
    #[must_use]
    pub const fn token_size(&self) -> usize {
        self.patch_size * self.merge_size
    }

    /// Number of float values in one flattened raw patch (`patch_temporal * 3 * patch_size^2 = 1176`).
    #[must_use]
    pub const fn patch_values(&self) -> usize {
        self.patch_temporal * CHANNELS * self.patch_size * self.patch_size
    }

    /// Window side length in patch units (`pos_emb_height = 32`, i.e. `32x32 = 1024` patches).
    #[must_use]
    pub const fn window_patches(&self) -> usize {
        self.pos_emb_height
    }
}

/// One preprocessed Muse Glimmer image ready for the vision encoder.
#[derive(Debug, Clone, PartialEq)]
pub struct MuseGlimmerPreparedImage {
    /// Patch grid height (even; multiple of `merge_size = 2`).
    pub grid_h: usize,
    /// Patch grid width (even; multiple of `merge_size = 2`).
    pub grid_w: usize,
    /// Number of merged `<|patch|>` visual tokens: `(grid_h / 2) * (grid_w / 2)`.
    pub merged_tokens: usize,
    /// Normalized temporal-2 patches `[grid_h * grid_w, 1176]` in raster `(gh, gw)` order,
    /// with each patch laid out as `(temporal=2, channel=3, py=14, px=14)`.
    pub patches: Vec<f32>,
    /// SHA-256 content hash of the original encoded image bytes.
    pub hash: [u8; 32],
}

impl MuseGlimmerPreparedImage {
    /// Number of unmerged raw patches (`grid_h * grid_w`).
    #[must_use]
    pub const fn num_raw_patches(&self) -> usize {
        self.grid_h * self.grid_w
    }

    /// Converts into the server's generic [`PreparedImage`] representation (`grid = [1, grid_h, grid_w]`).
    #[must_use]
    pub fn into_prepared_image(self) -> PreparedImage {
        PreparedImage {
            grid: [1, self.grid_h, self.grid_w],
            patches: self.patches,
            hash: self.hash,
        }
    }

    /// Clones into a [`PreparedImage`] (`grid = [1, grid_h, grid_w]`).
    #[must_use]
    pub fn to_prepared_image(&self) -> PreparedImage {
        PreparedImage {
            grid: [1, self.grid_h, self.grid_w],
            patches: self.patches.clone(),
            hash: self.hash,
        }
    }

    /// Borrows/reconstructs a [`MuseGlimmerPreparedImage`] from a [`PreparedImage`].
    pub fn from_prepared_image(img: &PreparedImage, merge_size: usize) -> anyhow::Result<Self> {
        let [t, grid_h, grid_w] = img.grid;
        ensure!(t == 1, "expected still image with grid[0] == 1, got {t}");
        ensure!(
            merge_size > 0
                && grid_h > 0
                && grid_w > 0
                && grid_h.is_multiple_of(merge_size)
                && grid_w.is_multiple_of(merge_size),
            "Muse Glimmer patch grid {grid_h}x{grid_w} must be positive multiples of merge_size ({merge_size})"
        );
        let merged_tokens = (grid_h / merge_size) * (grid_w / merge_size);
        Ok(Self {
            grid_h,
            grid_w,
            merged_tokens,
            patches: img.patches.clone(),
            hash: img.hash,
        })
    }
}

/// Exact port of Hugging Face `image_processing_muse_glimmer.py::smart_resize`.
///
/// Picks the integer `(target_height, target_width)` pixel size (both multiples of
/// `token_stride = patch_size * merge_size`) whose aspect ratio is closest to `height / width`
/// while staying within `max_tokens` merged tokens.
pub fn smart_resize(
    height: usize,
    width: usize,
    token_stride: usize,
    max_tokens: usize,
) -> anyhow::Result<(usize, usize)> {
    ensure!(
        height > 0 && width > 0,
        "image dimensions must be positive, got {height}x{width}"
    );
    ensure!(token_stride > 0, "token_stride must be positive");
    ensure!(max_tokens > 0, "max_tokens must be positive");

    let mut ideal_h = height as f64 / token_stride as f64;
    let mut ideal_w = width as f64 / token_stride as f64;
    let ratio = if ideal_h > 0.0 {
        ideal_w / ideal_h
    } else {
        1.0
    };
    if ideal_h * ideal_w > max_tokens as f64 {
        ideal_h = (max_tokens as f64 / ratio).sqrt();
        ideal_w = ideal_h * ratio;
    }

    #[expect(
        clippy::cast_sign_loss,
        reason = "ideal_h and ideal_w are non-negative"
    )]
    let h_vals = [ideal_h.floor() as usize, ideal_h.ceil() as usize];
    #[expect(
        clippy::cast_sign_loss,
        reason = "ideal_h and ideal_w are non-negative"
    )]
    let w_vals = [ideal_w.floor() as usize, ideal_w.ceil() as usize];

    let mut candidates: Vec<(usize, usize)> = Vec::with_capacity(4);
    for &ph in &h_vals {
        for &pw in &w_vals {
            if ph >= 1
                && pw >= 1
                && ph.saturating_mul(pw) <= max_tokens
                && !candidates.contains(&(ph, pw))
            {
                candidates.push((ph, pw));
            }
        }
    }
    if candidates.is_empty() {
        #[expect(
            clippy::cast_sign_loss,
            reason = "ideal_h and ideal_w are non-negative"
        )]
        let mut ph = (ideal_h.round() as usize).max(1);
        #[expect(
            clippy::cast_sign_loss,
            reason = "ideal_h and ideal_w are non-negative"
        )]
        let mut pw = (ideal_w.round() as usize).max(1);
        while ph.saturating_mul(pw) > max_tokens && (ph > 1 || pw > 1) {
            if ph >= pw && ph > 1 {
                ph -= 1;
            } else if pw > 1 {
                pw -= 1;
            } else {
                break;
            }
        }
        candidates.push((ph, pw));
    }

    let orig_ratio = height as f64 / width as f64;
    let mut best = candidates[0];
    let mut best_err = (best.0 as f64 / best.1 as f64 - orig_ratio).abs();
    for &(ph, pw) in &candidates[1..] {
        let err = (ph as f64 / pw as f64 - orig_ratio).abs();
        if err < best_err {
            best = (ph, pw);
            best_err = err;
        }
    }
    Ok((best.0 * token_stride, best.1 * token_stride))
}

/// Decodes, resizes, normalizes, and patchifies an encoded image (PNG/JPEG/WebP/GIF)
/// into a [`MuseGlimmerPreparedImage`].
///
/// The token count is bounded by both `cfg.max_image_tokens` and `max_pixels / token_size()^2`.
pub fn prepare_muse_glimmer_image(
    cfg: &MuseGlimmerVisionConfig,
    bytes: &[u8],
    max_pixels: usize,
) -> anyhow::Result<MuseGlimmerPreparedImage> {
    ensure!(max_pixels > 0, "max_pixels must be positive");
    let rgb = decode_rgb_plain(bytes)?;
    let hash = hash_bytes(bytes);
    prepare_muse_glimmer_rgb(cfg, &rgb, max_pixels, hash)
}

/// Prepares an already-decoded [`RgbImage`] into a [`MuseGlimmerPreparedImage`].
pub fn prepare_muse_glimmer_rgb(
    cfg: &MuseGlimmerVisionConfig,
    rgb: &RgbImage,
    max_pixels: usize,
    hash: [u8; 32],
) -> anyhow::Result<MuseGlimmerPreparedImage> {
    let token_stride = cfg.token_size();
    let max_tokens_from_pixels = (max_pixels / (token_stride * token_stride)).max(1);
    let effective_max_tokens = cfg.max_image_tokens.min(max_tokens_from_pixels).max(1);

    let (orig_w, orig_h) = (rgb.width() as usize, rgb.height() as usize);
    let (target_h, target_w) = smart_resize(orig_h, orig_w, token_stride, effective_max_tokens)?;

    let filter = match cfg.resample {
        2 => FilterType::Triangle,
        3 => FilterType::CatmullRom,
        _ => FilterType::Lanczos3, // PILImageResampling.LANCZOS == 1
    };
    let resized = if target_w == orig_w && target_h == orig_h {
        rgb.clone()
    } else {
        image::imageops::resize(rgb, target_w as u32, target_h as u32, filter)
    };

    let p = cfg.patch_size;
    let t_patch = cfg.patch_temporal;
    let m = cfg.merge_size;
    let grid_h = target_h / p;
    let grid_w = target_w / p;
    let merged_tokens = (grid_h / m) * (grid_w / m);

    let mut lut = [[0.0_f32; 256]; CHANNELS];
    for c in 0..CHANNELS {
        let mean = cfg.image_mean[c];
        let inv_std = 1.0_f32 / cfg.image_std[c];
        let rescale = cfg.rescale_factor;
        for (v, slot) in lut[c].iter_mut().enumerate() {
            *slot = (v as f32 * rescale - mean) * inv_std;
        }
    }

    let raw = resized.as_raw();
    let row_stride = target_w * CHANNELS;
    let patch_vals = cfg.patch_values();
    let mut patches = Vec::with_capacity(grid_h * grid_w * patch_vals);

    // Raster (gh, gw) order; per-patch layout is (temporal, channel, py, px) — matching
    // MuseGlimmerImageProcessor.patchify:
    //   patches = images.view(B, C, grid_h, P, grid_w, P).permute(0, 2, 4, 1, 3, 5)
    //   patches.unsqueeze(3).expand(..., T, ...).reshape(B, grid_h*grid_w, T*C*P*P)
    for gh in 0..grid_h {
        let y0 = gh * p;
        for gw in 0..grid_w {
            let x0 = gw * p;
            let patch_start = patches.len();
            // Fill temporal slice t = 0: layout (c, py, px).
            for (c, channel_lut) in lut.iter().enumerate() {
                for py in 0..p {
                    let row = (y0 + py) * row_stride;
                    for px in 0..p {
                        let px_val = raw[row + (x0 + px) * CHANNELS + c];
                        patches.push(channel_lut[usize::from(px_val)]);
                    }
                }
            }
            // Duplicate across remaining temporal slices (t = 1..patch_temporal) for still images.
            let single_frame_len = patches.len() - patch_start;
            for _ in 1..t_patch {
                patches.extend_from_within(patch_start..patch_start + single_frame_len);
            }
        }
    }

    Ok(MuseGlimmerPreparedImage {
        grid_h,
        grid_w,
        merged_tokens,
        patches,
        hash,
    })
}

/// Prompt token sequence for one Muse Glimmer image:
/// `[<|image_start|>, <|patch|> * img.merged_tokens, <|image_end|>]`.
#[must_use]
pub fn prompt_tokens(cfg: &MuseGlimmerVisionConfig, img: &MuseGlimmerPreparedImage) -> Vec<u32> {
    prompt_tokens_for_count(cfg, img.merged_tokens)
}

/// Prompt token sequence for a known merged-token count:
/// `[<|image_start|>, <|patch|> * merged_tokens, <|image_end|>]`.
#[must_use]
pub fn prompt_tokens_for_count(cfg: &MuseGlimmerVisionConfig, merged_tokens: usize) -> Vec<u32> {
    let mut ids = Vec::with_capacity(merged_tokens + 2);
    ids.push(cfg.image_start_token_id);
    ids.extend(std::iter::repeat_n(cfg.image_token_id, merged_tokens));
    ids.push(cfg.image_end_token_id);
    ids
}

/// Computes the 4-tap bilinear position-embedding gather indices and weights for a single image.
///
/// Exact port of `MuseGlimmerVisionPatchEmbedder.forward`:
/// `get_vision_interpolation_indices_and_weights(grid_thw[:, [0, 2, 1]], pos_side, mode="bilinear", align_corners=False, spatial_merge_size=1, padding="zeros")`.
///
/// Returns `(indices, weights)`, each of length `grid_h * grid_w * 4`.
#[must_use]
pub fn compute_pos_interp_taps(
    grid_h: usize,
    grid_w: usize,
    pos_side: usize,
) -> (Vec<u32>, Vec<f32>) {
    let n = grid_h * grid_w;
    let mut indices = Vec::with_capacity(n * 4);
    let mut weights = Vec::with_capacity(n * 4);
    if n == 0 || pos_side == 0 {
        return (indices, weights);
    }
    // `grid_thw[:, [0, 2, 1]]` swaps H and W, so `heights = grid_w`, `widths = grid_h`.
    let h_arg = grid_w;
    let w_arg = grid_h;
    let side_f = pos_side as f32;
    let side_i = i32::try_from(pos_side).unwrap_or(i32::MAX);

    for within in 0..n {
        let row = within / w_arg;
        let col = within % w_arg;

        let src_h = (row as f32 + 0.5) * side_f / h_arg as f32 - 0.5;
        let src_w = (col as f32 + 0.5) * side_f / w_arg as f32 - 0.5;
        let fh = src_h.floor() as i32;
        let fw = src_w.floor() as i32;

        let mut h_taps = [(0u32, 0.0_f32); 2];
        let mut w_taps = [(0u32, 0.0_f32); 2];
        for off in 0..2i32 {
            let rh = fh + off;
            #[expect(clippy::cast_sign_loss, reason = "clamped to 0..side_i")]
            let th = rh.clamp(0, side_i - 1) as u32;
            let wh = if rh >= 0 && rh < side_i {
                (1.0 - (src_h - rh as f32).abs()).max(0.0)
            } else {
                0.0
            };
            #[expect(clippy::cast_sign_loss, reason = "off is 0 or 1")]
            {
                h_taps[off as usize] = (th, wh);
            }

            let rw = fw + off;
            #[expect(clippy::cast_sign_loss, reason = "clamped to 0..side_i")]
            let tw = rw.clamp(0, side_i - 1) as u32;
            let ww = if rw >= 0 && rw < side_i {
                (1.0 - (src_w - rw as f32).abs()).max(0.0)
            } else {
                0.0
            };
            #[expect(clippy::cast_sign_loss, reason = "off is 0 or 1")]
            {
                w_taps[off as usize] = (tw, ww);
            }
        }

        for &(th, wh) in &h_taps {
            for &(tw, ww) in &w_taps {
                indices.push(th * pos_side as u32 + tw);
                weights.push(wh * ww);
            }
        }
    }
    (indices, weights)
}

/// Computes the window-attention permutation and cumulative segment lengths for one image.
///
/// Exact port of `get_vision_window_index([[1, grid_h, grid_w]], spatial_merge_size=1, window_size=window_patches*patch_size, patch_size=patch_size)`.
///
/// Returns `(window_index, reverse_index, cu_window_seqlens)`:
/// - `window_index[win_pos] = raster_pos`
/// - `reverse_index[raster_pos] = win_pos`
/// - `cu_window_seqlens`: strictly increasing boundaries starting at `0` and ending at `grid_h * grid_w`.
#[must_use]
pub fn compute_window_order(
    grid_h: usize,
    grid_w: usize,
    window_patches: usize,
) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
    let n = grid_h * grid_w;
    let wp = window_patches.max(1);
    let num_win_h = grid_h.div_ceil(wp);
    let num_win_w = grid_w.div_ceil(wp);

    let mut window_index = Vec::with_capacity(n);
    let mut cu_window_seqlens = Vec::with_capacity(num_win_h * num_win_w + 1);
    cu_window_seqlens.push(0u32);

    for wh in 0..num_win_h {
        let r0 = wh * wp;
        let r1 = (r0 + wp).min(grid_h);
        for ww in 0..num_win_w {
            let c0 = ww * wp;
            let c1 = (c0 + wp).min(grid_w);
            for r in r0..r1 {
                for c in c0..c1 {
                    window_index.push((r * grid_w + c) as u32);
                }
            }
            cu_window_seqlens.push(window_index.len() as u32);
        }
    }

    let mut reverse_index = vec![0u32; n];
    for (win_pos, &raster_pos) in window_index.iter().enumerate() {
        reverse_index[raster_pos as usize] = win_pos as u32;
    }

    (window_index, reverse_index, cu_window_seqlens)
}

/// Computes the half-dimension 2D axial RoPE `cos` and `sin` tables for window-ordered patches.
///
/// Exact port of `MuseGlimmerVisionModel.forward` + `MuseGlimmerVisionRotaryEmbedding.forward`:
/// - `position_ids = get_vision_position_ids([[1, grid_h, grid_w]], spatial_merge_size=1).flip(-1) + 1`
///   -> for raster patch `(gh, gw)`, `pos = (gw + 1, gh + 1)`.
/// - Reordered by `window_index`.
/// - `spatial_dim = head_dim / 2`, `inv_freq[k] = 1 / rope_theta^(2k / spatial_dim)` for `k in 0..spatial_dim/2`.
/// - Returns `(cos_half, sin_half)` each of length `window_index.len() * (head_dim / 2)`,
///   where `cos = [cos_half, cos_half]` matches `rotate_half` across `head_dim`.
#[must_use]
pub fn compute_rope_cos_sin(
    grid_h: usize,
    grid_w: usize,
    window_index: &[u32],
    head_dim: usize,
    rope_theta: f32,
) -> (Vec<f32>, Vec<f32>) {
    let _ = grid_h;
    let half_dim = head_dim / 2;
    let num_freqs = half_dim / 2;
    let inv_freq: Vec<f32> = (0..num_freqs)
        .map(|k| 1.0_f32 / rope_theta.powf((2 * k) as f32 / half_dim as f32))
        .collect();

    let n = window_index.len();
    let mut cos_half = Vec::with_capacity(n * half_dim);
    let mut sin_half = Vec::with_capacity(n * half_dim);

    for &raster_pos in window_index {
        let rp = raster_pos as usize;
        let gh = rp / grid_w;
        let gw = rp % grid_w;
        // `position_ids.flip(-1) + 1`: column 0 is `gw + 1`, column 1 is `gh + 1`.
        let p0 = (gw + 1) as f32;
        let p1 = (gh + 1) as f32;

        for &f in &inv_freq {
            let a = p0 * f;
            cos_half.push(a.cos());
            sin_half.push(a.sin());
        }
        for &f in &inv_freq {
            let a = p1 * f;
            cos_half.push(a.cos());
            sin_half.push(a.sin());
        }
    }

    (cos_half, sin_half)
}

fn find_token_id_in_json(json_str: &str, token: &str) -> Option<u32> {
    let val: Value = serde_json::from_str(json_str).ok()?;
    // tokenizer_config.json: added_tokens_decoder: { "200080": { "content": "<|image_start|>" } }
    if let Some(map) = val.get("added_tokens_decoder").and_then(Value::as_object) {
        for (id_str, entry) in map {
            if entry.get("content").and_then(Value::as_str) == Some(token)
                && let Ok(id) = id_str.parse::<u32>()
            {
                return Some(id);
            }
        }
    }
    // tokenizer.json: added_tokens: [ { "id": 200080, "content": "<|image_start|>" } ]
    if let Some(arr) = val.get("added_tokens").and_then(Value::as_array) {
        for entry in arr {
            if entry.get("content").and_then(Value::as_str) == Some(token)
                && let Some(id) = entry.get("id").and_then(Value::as_u64)
            {
                return u32::try_from(id).ok();
            }
        }
    }
    None
}

fn get_usize(v: &Value, key: &str, default: usize) -> usize {
    v.get(key)
        .and_then(Value::as_u64)
        .and_then(|x| usize::try_from(x).ok())
        .unwrap_or(default)
}

fn get_u32(v: &Value, key: &str, default: u32) -> u32 {
    v.get(key)
        .and_then(Value::as_u64)
        .and_then(|x| u32::try_from(x).ok())
        .unwrap_or(default)
}

fn get_f32(v: &Value, key: &str, default: f32) -> f32 {
    v.get(key)
        .and_then(Value::as_f64)
        .map_or(default, |x| x as f32)
}

fn get_rgb_f32(v: &Value, key: &str, default: [f32; 3]) -> [f32; 3] {
    let Some(arr) = v.get(key).and_then(Value::as_array) else {
        return default;
    };
    if arr.len() != 3 {
        return default;
    }
    let mut out = default;
    for (i, slot) in out.iter_mut().enumerate() {
        if let Some(x) = arr[i].as_f64() {
            *slot = x as f32;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use image::{ImageFormat, Rgb};

    use super::*;

    fn test_config() -> MuseGlimmerVisionConfig {
        let cfg_json = r#"{
            "model_type": "muse_glimmer",
            "image_token_id": 200092,
            "video_token_id": 200091,
            "out_hidden_size": 6144,
            "projector_hidden_size": 4096,
            "projector_hidden_act": "gelu",
            "text_config": { "hidden_size": 6656, "rms_norm_eps": 1e-5 },
            "vision_config": {
                "hidden_size": 1536,
                "intermediate_size": 8960,
                "num_hidden_layers": 50,
                "num_attention_heads": 16,
                "patch_size": 14,
                "patch_temporal": 2,
                "merge_size": 2,
                "pos_emb_height": 32,
                "pos_emb_width": 32,
                "max_position_embeddings": 1024,
                "layer_norm_eps": 1e-5,
                "rope_parameters": { "rope_theta": 10000.0, "rope_type": "default" },
                "use_ij_pos_encoding": true
            }
        }"#;
        let proc_json = r#"{
            "image_processor": {
                "do_convert_rgb": true,
                "do_normalize": true,
                "do_rescale": true,
                "do_resize": true,
                "image_mean": [0.5, 0.5, 0.5],
                "image_std": [0.5, 0.5, 0.5],
                "max_image_tokens": 4096,
                "merge_size": 2,
                "patch_size": 14,
                "resample": 1,
                "rescale_factor": 0.00392156862745098,
                "temporal_patch_size": 2
            }
        }"#;
        let tok_json = r#"{
            "added_tokens": [
                { "id": 200080, "content": "<|image_start|>" },
                { "id": 200081, "content": "<|image_end|>" },
                { "id": 200092, "content": "<|patch|>" }
            ]
        }"#;
        MuseGlimmerVisionConfig::from_json_str(cfg_json, Some(proc_json), Some(tok_json))
            .expect("valid test config")
    }

    fn encode_png(img: &RgbImage) -> Vec<u8> {
        let mut out = Cursor::new(Vec::new());
        img.write_to(&mut out, ImageFormat::Png).expect("png");
        out.into_inner()
    }

    #[test]
    fn config_defaults_and_layer_types() {
        let cfg = test_config();
        assert_eq!(cfg.hidden_size, 1536);
        assert_eq!(cfg.head_dim, 96);
        assert_eq!(cfg.patch_values(), 1176);
        assert_eq!(cfg.token_size(), 28);
        assert_eq!(cfg.image_start_token_id, 200_080);
        assert_eq!(cfg.image_end_token_id, 200_081);
        assert_eq!(cfg.image_token_id, 200_092);
        // 3:1 window/full plus last layer (49) full -> 13 full layers.
        let full_layers: Vec<usize> = cfg
            .is_full_attention
            .iter()
            .enumerate()
            .filter_map(|(i, &f)| f.then_some(i))
            .collect();
        assert_eq!(
            full_layers,
            vec![3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 49]
        );
    }

    #[test]
    fn smart_resize_preserves_multiples_and_cap() {
        // Exact multiple of 28 stays exact.
        let (h, w) = smart_resize(224, 448, 28, 4096).unwrap();
        assert_eq!((h, w), (224, 448));

        // Large image is scaled down to stay under max_tokens.
        let (h, w) = smart_resize(4000, 3000, 28, 1024).unwrap();
        assert_eq!(h % 28, 0);
        assert_eq!(w % 28, 0);
        assert!((h / 28) * (w / 28) <= 1024);
        assert!((h as f64 / w as f64 - 4000.0 / 3000.0).abs() < 0.05);

        // Tiny image rounds up to at least 1x1 token (28x28).
        let (h, w) = smart_resize(5, 7, 28, 4096).unwrap();
        assert_eq!((h, w), (28, 28));
    }

    #[test]
    fn prepare_and_patch_packing_layout() {
        let cfg = test_config();
        // 56x28 image -> grid_h = 2, grid_w = 4, raw patches = 8, merged_tokens = 2.
        let mut img = RgbImage::from_pixel(56, 28, Rgb([0, 128, 255]));
        // Distinct pixel at (x=14, y=0) -> patch (gh=0, gw=1), local (py=0, px=0).
        img.put_pixel(14, 0, Rgb([255, 0, 0]));
        let bytes = encode_png(&img);

        let prepared = prepare_muse_glimmer_image(&cfg, &bytes, cfg.max_pixels).unwrap();
        assert_eq!(prepared.grid_h, 2);
        assert_eq!(prepared.grid_w, 4);
        assert_eq!(prepared.num_raw_patches(), 8);
        assert_eq!(prepared.merged_tokens, 2);
        assert_eq!(prepared.patches.len(), 8 * 1176);

        // Patch 1 (gh=0, gw=1): layout (t=2, c=3, py=14, px=14).
        let p1 = &prepared.patches[1176..2 * 1176];
        // Temporal slice 0 and slice 1 must be identical for a still image.
        assert_eq!(&p1[..588], &p1[588..]);
        // At (py=0, px=0): R=255 -> +1.0, G=0 -> -1.0, B=0 -> -1.0.
        assert!((p1[0] - 1.0).abs() < 1e-5);
        assert!((p1[196] - (-1.0)).abs() < 1e-5);
        assert!((p1[392] - (-1.0)).abs() < 1e-5);
        // At (py=0, px=1): background R=0 -> -1.0, G=128 -> ~0.0039, B=255 -> +1.0.
        assert!((p1[1] - (-1.0)).abs() < 1e-5);
        assert!((p1[393] - 1.0).abs() < 1e-5);

        let toks = prompt_tokens(&cfg, &prepared);
        assert_eq!(toks, vec![200_080, 200_092, 200_092, 200_081]);
    }

    #[test]
    fn window_order_and_rope_shapes() {
        // 36x40 patches -> 2x2 windows of sizes 32x32, 32x8, 4x32, 4x8.
        let (win, rev, cu) = compute_window_order(36, 40, 32);
        assert_eq!(win.len(), 36 * 40);
        assert_eq!(rev.len(), 36 * 40);
        assert_eq!(cu, vec![0, 1024, 1280, 1408, 1440]);
        for (i, &w) in win.iter().enumerate() {
            assert_eq!(rev[w as usize], i as u32);
        }

        let (cos_h, sin_h) = compute_rope_cos_sin(36, 40, &win, 96, 10_000.0);
        assert_eq!(cos_h.len(), 36 * 40 * 48);
        assert_eq!(sin_h.len(), 36 * 40 * 48);
        // Check unit circle identity cos^2 + sin^2 == 1.
        for (&c, &s) in cos_h.iter().zip(sin_h.iter()) {
            assert!((c * c + s * s - 1.0).abs() < 1e-5);
        }
    }

    #[test]
    fn pos_interp_taps_exact_32x32_identity() {
        // At grid_h = 32, grid_w = 32, half-pixel bilinear aligns exactly with grid centers.
        let (idx, w) = compute_pos_interp_taps(32, 32, 32);
        assert_eq!(idx.len(), 1024 * 4);
        assert_eq!(w.len(), 1024 * 4);
        for p in 0..1024 {
            let sum: f32 = w[p * 4..(p + 1) * 4].iter().sum();
            assert!((sum - 1.0).abs() < 1e-5, "patch {p} weight sum = {sum}");
            // Exact center hits tap 0 with weight 1.0 at index p.
            assert_eq!(idx[p * 4], p as u32);
            assert!((w[p * 4] - 1.0).abs() < 1e-5);
        }
    }
}
