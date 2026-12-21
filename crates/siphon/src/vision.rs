//! CPU image preprocessing for the vision encoder.
//!
//! `prepare` turns encoded image bytes into normalized 20 x 20 patches in the order the
//! encoder consumes them, following Transformers' `Inkling2ImageProcessor`: decode, apply
//! the EXIF orientation, composite transparency onto a gray checkerboard, pad to a multiple
//! of 40 pixels and normalize. The reference never resizes. This module adds one step it
//! lacks: an image above a pixel limit is shrunk with PIL's bicubic filter first.
//! `docs/vision.md` describes every step.

use std::{fs, io::Cursor, path::Path};

use anyhow::{Context as _, bail, ensure};
use image::{DynamicImage, ImageDecoder, ImageFormat, ImageReader, RgbImage, RgbaImage};
use serde::Deserialize;
use sha2::{Digest as _, Sha256};

/// Default for [`VisionConfig::max_pixels`]: 1920 x 1080, so a 1080p screenshot keeps its
/// size and costs 1,296 tokens.
pub const DEFAULT_MAX_PIXELS: usize = 1920 * 1080;

/// Minimum image pixel budget accepted by the planner and server.
pub const MIN_IMAGE_PIXELS: usize = 1600;

/// Values in one patch: 20 x 20 pixels x 3 channels.
const CHANNELS: usize = 3;

/// The vision encoder's hyperparameters and the image processor's settings, read from the
/// checkpoint's `config.json`, `processor_config.json` and `tokenizer_config.json`.
#[derive(Debug, Clone, PartialEq)]
pub struct VisionConfig {
    /// Width of the vision encoder's residual stream.
    pub hidden_size: usize,
    /// Number of transformer layers in the vision encoder.
    pub num_hidden_layers: usize,
    /// Number of attention heads per encoder layer.
    pub num_attention_heads: usize,
    /// MLP width: `hidden_size * mlp_ratio`.
    pub intermediate_size: usize,
    /// Side of one encoder patch in pixels.
    pub patch_size: usize,
    /// Side, in patches, of the square merged into one text token.
    pub merge_size: usize,
    /// Side of the learned position embedding grid.
    pub posemb_grid_size: usize,
    /// Hidden width of the projector that maps merged patches to text embeddings.
    pub projection_hidden_dim: usize,
    /// Whether the vision projector's linear layers use bias.
    pub projector_bias: bool,
    /// Epsilon used by vision layer normalization.
    pub layer_norm_eps: f32,
    /// Width of the text embeddings produced by the vision projector.
    pub text_hidden_size: usize,
    /// Axial rotary base. `config.json` sets none, so this is Transformers' default.
    pub rope_theta: f32,
    /// Per-channel mean on the 0 to 255 scale, after folding in the rescale factor.
    pub mean: [f32; 3],
    /// Per-channel standard deviation on the same scale as [`Self::mean`].
    pub std: [f32; 3],
    /// `<|unused_200054|>`, repeated once per image token.
    pub image_token_id: u32,
    /// `<|content_image|>`, which opens an image block.
    pub content_image_id: u32,
    /// `<|end_message|>`, which closes it.
    pub end_message_id: u32,
    /// Images with more pixels are shrunk to fit before patching. Not in the reference.
    pub max_pixels: usize,
}

#[derive(Deserialize)]
struct ConfigFile {
    vision_config: VisionConfigFile,
}

#[derive(Deserialize)]
struct VisionConfigFile {
    hidden_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    mlp_ratio: f64,
    native_patch_size: usize,
    adapter_merge_size: usize,
    posemb_grid_size: usize,
    projection_hidden_dim: usize,
    projector_bias: bool,
    layer_norm_eps: f32,
    text_hidden_size: usize,
}

#[derive(Deserialize)]
struct ProcessorFile {
    image_processor: ImageProcessorFile,
    image_token: String,
}

#[derive(Deserialize)]
struct ImageProcessorFile {
    do_convert_rgb: bool,
    do_normalize: bool,
    do_rescale: bool,
    image_mean: [f64; 3],
    image_std: [f64; 3],
    rescale_factor: f64,
    size: Size,
}

#[derive(Deserialize)]
struct Size {
    height: usize,
    width: usize,
}

#[derive(Deserialize)]
struct TokenizerConfigFile {
    added_tokens_decoder: std::collections::HashMap<String, AddedToken>,
}

#[derive(Deserialize)]
struct AddedToken {
    content: String,
}

impl VisionConfig {
    /// Reads the vision settings from the checkpoint folder `model_dir`.
    ///
    /// # Errors
    ///
    /// Returns an error if any of the configuration files cannot be read or
    /// [`Self::from_json`] rejects its contents.
    pub fn load(model_dir: &Path) -> anyhow::Result<Self> {
        let read = |name: &str| {
            let path = model_dir.join(name);
            fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))
        };
        Self::from_json(
            &read("config.json")?,
            &read("processor_config.json")?,
            &read("tokenizer_config.json")?,
        )
    }

    /// Parses the contents of `config.json`, `processor_config.json` and
    /// `tokenizer_config.json`.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid JSON or a missing required field or added token.
    /// Also rejects processor settings incompatible with RGB patch normalization.
    #[expect(
        clippy::cast_sign_loss,
        reason = "Validated non-negative token ID parsed from tokenizer config."
    )]
    pub fn from_json(config: &str, processor: &str, tokenizer: &str) -> anyhow::Result<Self> {
        let v = serde_json::from_str::<ConfigFile>(config)
            .context("parsing vision_config in config.json")?
            .vision_config;
        let p: ProcessorFile =
            serde_json::from_str(processor).context("parsing processor_config.json")?;
        let t: TokenizerConfigFile =
            serde_json::from_str(tokenizer).context("parsing tokenizer_config.json")?;
        let ip = p.image_processor;
        ensure!(
            ip.do_convert_rgb && ip.do_normalize && ip.do_rescale,
            "the image processor must convert to RGB, rescale and normalize"
        );
        let token = v.native_patch_size * v.adapter_merge_size;
        ensure!(
            ip.size.height == token && ip.size.width == token,
            "processor size {}x{} is not patch size x merge size ({token})",
            ip.size.height,
            ip.size.width
        );
        let id = |content: &str| {
            t.added_tokens_decoder
                .iter()
                .find(|(_, tok)| tok.content == content)
                .map(|(id, _)| id.parse::<u32>())
                .with_context(|| format!("{content} is not an added token"))?
                .with_context(|| format!("bad id for {content}"))
        };
        // Transformers fuses rescale and normalize: mean and std are divided by the rescale
        // factor, as F32 tensors times a Python float, and the pixels are not rescaled.
        let fold = |x: f64| (x as f32) * ((1.0 / ip.rescale_factor) as f32);
        Ok(Self {
            hidden_size: v.hidden_size,
            num_hidden_layers: v.num_hidden_layers,
            num_attention_heads: v.num_attention_heads,
            intermediate_size: (v.hidden_size as f64 * v.mlp_ratio) as usize,
            patch_size: v.native_patch_size,
            merge_size: v.adapter_merge_size,
            posemb_grid_size: v.posemb_grid_size,
            projection_hidden_dim: v.projection_hidden_dim,
            projector_bias: v.projector_bias,
            layer_norm_eps: v.layer_norm_eps,
            text_hidden_size: v.text_hidden_size,
            rope_theta: 10_000.0,
            mean: ip.image_mean.map(fold),
            std: ip.image_std.map(fold),
            image_token_id: id(&p.image_token)?,
            content_image_id: id("<|content_image|>")?,
            end_message_id: id("<|end_message|>")?,
            max_pixels: DEFAULT_MAX_PIXELS,
        })
    }

    /// Side of the pixel square that becomes one text token: 40.
    #[must_use]
    pub fn token_size(&self) -> usize {
        self.patch_size * self.merge_size
    }

    /// Values in one patch row: 1200.
    #[must_use]
    pub fn patch_len(&self) -> usize {
        self.patch_size * self.patch_size * CHANNELS
    }
}

/// One image, decoded and cut into normalized patches.
#[derive(Debug, Clone, PartialEq)]
pub struct PreparedImage {
    /// Temporal, height and width in 20-pixel patches after any resize and the padding.
    /// The first entry is always 1; height and width are even.
    pub grid: [usize; 3],
    /// `[patches, 1200]`: token rows, then token columns, then the 2 x 2 patches of a
    /// token (top-left, top-right, bottom-left, bottom-right), each in (y, x, channel)
    /// order. The encoder's patch embedding is one product over these rows.
    pub patches: Vec<f32>,
    /// SHA-256 of the encoded image bytes.
    pub hash: [u8; 32],
}

impl PreparedImage {
    /// Placeholder tokens the image expands to: one per 2 x 2 patches.
    #[must_use]
    pub fn tokens(&self) -> usize {
        self.grid[0] * self.grid[1] * self.grid[2] / 4
    }

    /// Rows of `patches`.
    #[must_use]
    pub fn num_patches(&self) -> usize {
        self.grid[0] * self.grid[1] * self.grid[2]
    }
}

/// Decodes `bytes` (PNG, JPEG, WebP, or the first frame of a GIF) and prepares it, shrinking
/// it to at most `cfg.max_pixels` pixels.
///
/// # Errors
///
/// Returns an error for invalid or unsupported image data or a zero pixel limit.
pub fn prepare(cfg: &VisionConfig, bytes: &[u8]) -> anyhow::Result<PreparedImage> {
    prepare_with_max_pixels(cfg, bytes, cfg.max_pixels)
}

/// [`prepare`] with an explicit pixel limit instead of `cfg.max_pixels`.
///
/// # Errors
///
/// Returns an error for invalid or unsupported image data or a zero pixel limit.
pub fn prepare_with_max_pixels(
    cfg: &VisionConfig,
    bytes: &[u8],
    max_pixels: usize,
) -> anyhow::Result<PreparedImage> {
    ensure!(max_pixels > 0, "max_pixels must be positive");
    let mut rgb = decode_rgb(bytes)?;
    if let Some((w, h)) = limited_size(rgb.width() as usize, rgb.height() as usize, max_pixels) {
        rgb = resize_bicubic(&rgb, w, h);
    }
    let (grid, patches) = patchify(cfg, &rgb);
    Ok(PreparedImage {
        grid,
        patches,
        hash: Sha256::digest(bytes).into(),
    })
}

/// The ids that stand for one image: `<|content_image|>`, one `<|unused_200054|>` per token
/// and `<|end_message|>`. The caller writes the role header in front, as for a text block.
#[must_use]
pub fn prompt_tokens(cfg: &VisionConfig, image: &PreparedImage) -> Vec<u32> {
    let mut ids = Vec::with_capacity(image.tokens() + 2);
    ids.push(cfg.content_image_id);
    ids.extend(std::iter::repeat_n(cfg.image_token_id, image.tokens()));
    ids.push(cfg.end_message_id);
    ids
}

/// CPU image & video preprocessing for Qwen 4 / Qwen3-VL (`Qwen4VLProcessor`).
///
/// Follows `Qwen2VLImageProcessorFast`: EXIF-aware RGB decode, `smart_resize` to multiples of
/// `patch_size * merge_size` (32 px) within `[min_pixels, max_pixels]`, Pillow bicubic resize,
/// channel normalization `(v / 255 - mean) / std`, temporal pairing (`temporal_patch_size = 2`),
/// and patch packing in `(bh, bw, mh, mw, c, dt, py, px)` merge-block order (`1536` floats/patch).
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4VisionProcessor {
    pub patch_size: usize,
    pub temporal_patch_size: usize,
    pub merge_size: usize,
    pub min_pixels: usize,
    pub max_pixels: usize,
    /// Minimum pixels per video frame (`video_preprocessor_config.json`, default `4096`).
    pub video_min_pixels: usize,
    /// Total pixel budget across all video frames (`video_preprocessor_config.json`, default `25_165_824`).
    pub video_max_pixels: usize,
    pub mean: [f32; 3],
    pub std: [f32; 3],
    pub vision_start_id: u32,
    pub vision_end_id: u32,
    pub image_token_id: u32,
    pub video_token_id: u32,
}

#[derive(Deserialize)]
struct Qwen4PreprocessorFile {
    #[serde(default)]
    size: Option<Qwen4PreprocessorSize>,
    #[serde(default)]
    patch_size: Option<usize>,
    #[serde(default)]
    temporal_patch_size: Option<usize>,
    #[serde(default)]
    merge_size: Option<usize>,
    #[serde(default)]
    image_mean: Option<[f32; 3]>,
    #[serde(default)]
    image_std: Option<[f32; 3]>,
}

#[derive(Deserialize)]
struct Qwen4PreprocessorSize {
    #[serde(default)]
    shortest_edge: Option<usize>,
    #[serde(default)]
    longest_edge: Option<usize>,
}

impl Qwen4VisionProcessor {
    /// Loads Qwen 4 image/video preprocessing parameters from `<dir>/config.json` and
    /// `<dir>/preprocessor_config.json`, clamping `max_pixels` to `max_pixels_limit`.
    ///
    /// # Errors
    ///
    /// Returns an error if `config.json` has no `vision_config` or cannot be parsed.
    pub fn load(dir: &Path, max_pixels_limit: usize) -> anyhow::Result<Self> {
        let (vcfg, tokens) = crate::qwen4::Qwen4VisionConfig::load_with_tokens(dir)?;
        let pre_path = dir.join("preprocessor_config.json");
        let pre: Qwen4PreprocessorFile = if pre_path.exists() {
            let text = fs::read_to_string(&pre_path)
                .with_context(|| format!("reading {}", pre_path.display()))?;
            serde_json::from_str(&text)
                .with_context(|| format!("parsing {}", pre_path.display()))?
        } else {
            Qwen4PreprocessorFile {
                size: None,
                patch_size: None,
                temporal_patch_size: None,
                merge_size: None,
                image_mean: None,
                image_std: None,
            }
        };
        let min_pixels = pre
            .size
            .as_ref()
            .and_then(|s| s.shortest_edge)
            .unwrap_or(65_536);
        let cfg_max = pre
            .size
            .as_ref()
            .and_then(|s| s.longest_edge)
            .unwrap_or(16_777_216);
        let max_pixels = max_pixels_limit.min(cfg_max).max(min_pixels);
        let vid_pre_path = dir.join("video_preprocessor_config.json");
        let vid_pre: Option<Qwen4PreprocessorFile> = if vid_pre_path.exists() {
            let text = fs::read_to_string(&vid_pre_path)
                .with_context(|| format!("reading {}", vid_pre_path.display()))?;
            Some(
                serde_json::from_str(&text)
                    .with_context(|| format!("parsing {}", vid_pre_path.display()))?,
            )
        } else {
            None
        };
        let video_min_pixels = vid_pre
            .as_ref()
            .and_then(|p| p.size.as_ref())
            .and_then(|s| s.shortest_edge)
            .unwrap_or(4096);
        let video_max_pixels = vid_pre
            .as_ref()
            .and_then(|p| p.size.as_ref())
            .and_then(|s| s.longest_edge)
            .unwrap_or(25_165_824);
        Ok(Self {
            patch_size: pre.patch_size.unwrap_or(vcfg.patch_size),
            temporal_patch_size: pre.temporal_patch_size.unwrap_or(vcfg.temporal_patch_size),
            merge_size: pre.merge_size.unwrap_or(vcfg.spatial_merge_size),
            min_pixels,
            max_pixels,
            video_min_pixels,
            video_max_pixels,
            mean: pre.image_mean.unwrap_or([0.5, 0.5, 0.5]),
            std: pre.image_std.unwrap_or([0.5, 0.5, 0.5]),
            vision_start_id: tokens.vision_start_token_id,
            vision_end_id: tokens.vision_end_token_id,
            image_token_id: tokens.image_token_id,
            video_token_id: tokens.video_token_id,
        })
    }

    /// Pixels per merged visual token side (`patch_size * merge_size = 32`).
    #[must_use]
    pub const fn token_size(&self) -> usize {
        self.patch_size * self.merge_size
    }

    /// Exact port of `Qwen2VLImageProcessorFast.smart_resize(height, width, factor, min, max)`.
    ///
    /// Returns `(new_width, new_height)` both divisible by `factor = patch_size * merge_size`.
    ///
    /// # Errors
    ///
    /// Returns an error if dimensions are zero or aspect ratio exceeds 200:1.
    #[expect(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "image dimensions are positive pixel counts"
    )]
    pub fn smart_resize(
        width: usize,
        height: usize,
        factor: usize,
        min_pixels: usize,
        max_pixels: usize,
    ) -> anyhow::Result<(usize, usize)> {
        ensure!(width > 0 && height > 0, "image has zero dimension");
        ensure!(factor > 0, "factor must be positive");
        let max_side = width.max(height);
        let min_side = width.min(height);
        ensure!(
            max_side <= min_side * 200,
            "image aspect ratio ({max_side}:{min_side}) exceeds 200:1"
        );
        let f = factor as f64;
        let mut h_bar = ((height as f64 / f).round() as usize * factor).max(factor);
        let mut w_bar = ((width as f64 / f).round() as usize * factor).max(factor);
        if h_bar * w_bar > max_pixels {
            let beta = ((height * width) as f64 / max_pixels as f64).sqrt();
            h_bar = (((height as f64 / beta / f).floor() as usize) * factor).max(factor);
            w_bar = (((width as f64 / beta / f).floor() as usize) * factor).max(factor);
            while h_bar * w_bar > max_pixels && (h_bar > factor || w_bar > factor) {
                if h_bar >= w_bar && h_bar > factor {
                    h_bar -= factor;
                } else if w_bar > factor {
                    w_bar -= factor;
                } else {
                    break;
                }
            }
        } else if h_bar * w_bar < min_pixels {
            let beta = (min_pixels as f64 / (height * width) as f64).sqrt();
            h_bar = (((height as f64 * beta / f).ceil() as usize) * factor).max(factor);
            w_bar = (((width as f64 * beta / f).ceil() as usize) * factor).max(factor);
        }
        Ok((w_bar, h_bar))
    }

    /// Prepares a single encoded image into a [`PreparedImage`] (`grid = [1, grid_h, grid_w]`,
    /// `1536` floats per patch in merge-block order).
    ///
    /// # Errors
    ///
    /// Returns an error if decoding or resizing fails.
    pub fn prepare_image(&self, bytes: &[u8]) -> anyhow::Result<PreparedImage> {
        self.prepare_image_with_max_pixels(bytes, self.max_pixels)
    }

    /// Like [`Self::prepare_image`] with an explicit `max_pixels` limit.
    ///
    /// # Errors
    ///
    /// Returns an error if decoding or resizing fails.
    pub fn prepare_image_with_max_pixels(
        &self,
        bytes: &[u8],
        max_pixels: usize,
    ) -> anyhow::Result<PreparedImage> {
        let rgb = decode_rgb_plain(bytes)?;
        let min_p = self.min_pixels.min(max_pixels);
        let (nw, nh) = Self::smart_resize(
            rgb.width() as usize,
            rgb.height() as usize,
            self.token_size(),
            min_p,
            max_pixels,
        )?;
        let resized = if nw == rgb.width() as usize && nh == rgb.height() as usize {
            rgb
        } else {
            resize_bicubic(&rgb, nw, nh)
        };
        let (grid, patches) = self.patchify_pair(&resized, &resized);
        Ok(PreparedImage {
            grid,
            patches,
            hash: Sha256::digest(bytes).into(),
        })
    }

    /// Prepares a sequence of encoded video frames into per-temporal-pair [`PreparedImage`]s
    /// (pairing `(frame[2t], frame[2t+1])`, duplicating the last frame if odd), each with
    /// `grid = [1, grid_h, grid_w]`.
    ///
    /// # Errors
    ///
    /// Returns an error if `frames` is empty or any frame cannot be decoded.
    pub fn prepare_video_frames(
        &self,
        frames: &[Vec<u8>],
        max_pixels_per_frame: usize,
    ) -> anyhow::Result<Vec<PreparedImage>> {
        ensure!(!frames.is_empty(), "video has no frames");
        let mut decoded = Vec::with_capacity(frames.len());
        for frame_bytes in frames {
            let rgb = decode_rgb_plain(frame_bytes)?;
            let hash: [u8; 32] = Sha256::digest(frame_bytes).into();
            decoded.push((rgb, hash));
        }
        self.prepare_video_rgb_frames(&decoded, max_pixels_per_frame)
    }

    /// Prepares pre-decoded RGB video frames (paired with per-frame content hashes) into
    /// per-temporal-pair [`PreparedImage`]s without an intermediate image-format round-trip.
    ///
    /// # Errors
    ///
    /// Returns an error if `frames` is empty or resizing fails.
    pub fn prepare_video_rgb_frames(
        &self,
        frames: &[(RgbImage, [u8; 32])],
        max_pixels_per_frame: usize,
    ) -> anyhow::Result<Vec<PreparedImage>> {
        ensure!(!frames.is_empty(), "video has no frames");
        let first = &frames[0].0;
        let min_p = self.video_min_pixels.min(max_pixels_per_frame);
        let (nw, nh) = Self::smart_resize(
            first.width() as usize,
            first.height() as usize,
            self.token_size(),
            min_p,
            max_pixels_per_frame,
        )?;
        let mut resized = Vec::with_capacity(frames.len());
        for (rgb, _) in frames {
            if rgb.width() as usize == nw && rgb.height() as usize == nh {
                resized.push(rgb.clone());
            } else {
                resized.push(resize_bicubic(rgb, nw, nh));
            }
        }
        let step = self.temporal_patch_size.max(1);
        let pairs = resized.len().div_ceil(step);
        let mut out = Vec::with_capacity(pairs);
        for t in 0..pairs {
            let i0 = t * step;
            let i1 = (i0 + 1).min(resized.len() - 1);
            let (grid, patches) = self.patchify_pair(&resized[i0], &resized[i1]);
            let mut hasher = Sha256::new();
            hasher.update(frames[i0].1);
            hasher.update(frames[i1].1);
            out.push(PreparedImage {
                grid,
                patches,
                hash: hasher.finalize().into(),
            });
        }
        Ok(out)
    }

    /// Placeholder token IDs for one Qwen 4 image:
    /// `<|vision_start|>`, `tokens` × `<|image_pad|>`, `<|vision_end|>`.
    #[must_use]
    pub fn prompt_tokens(&self, image: &PreparedImage) -> Vec<u32> {
        let mut ids = Vec::with_capacity(image.tokens() + 2);
        ids.push(self.vision_start_id);
        ids.extend(std::iter::repeat_n(self.image_token_id, image.tokens()));
        ids.push(self.vision_end_id);
        ids
    }

    /// Placeholder token IDs for one Qwen 4 video temporal frame:
    /// `<|vision_start|>`, `tokens` × `<|video_pad|>`, `<|vision_end|>`.
    #[must_use]
    pub fn video_frame_tokens(&self, frame: &PreparedImage) -> Vec<u32> {
        let mut ids = Vec::with_capacity(frame.tokens() + 2);
        ids.push(self.vision_start_id);
        ids.extend(std::iter::repeat_n(self.video_token_id, frame.tokens()));
        ids.push(self.vision_end_id);
        ids
    }

    /// Packs a temporal pair `(f0, f1)` of equal-sized RGB images into
    /// `[grid_h * grid_w, 3 * 2 * patch_size * patch_size]` floats in merge-block order
    /// `(bh, bw, mh, mw)` with per-patch layout `(c, dt, py, px)`.
    fn patchify_pair(&self, f0: &RgbImage, f1: &RgbImage) -> ([usize; 3], Vec<f32>) {
        let (w, h) = (f0.width() as usize, f0.height() as usize);
        let p = self.patch_size;
        let m = self.merge_size;
        let grid_h = h / p;
        let grid_w = w / p;
        let blocks_h = grid_h / m;
        let blocks_w = grid_w / m;
        let mut lut = [[0.0f32; 256]; CHANNELS];
        for c in 0..CHANNELS {
            let mean = self.mean[c];
            let inv_std = 1.0 / self.std[c];
            for (v, slot) in lut[c].iter_mut().enumerate() {
                #[expect(clippy::cast_precision_loss, reason = "u8 pixel value 0..=255")]
                let norm = (v as f32 / 255.0 - mean) * inv_std;
                *slot = norm;
            }
        }
        let s0 = f0.as_raw();
        let s1 = f1.as_raw();
        let stride = w * CHANNELS;
        let patch_vals = CHANNELS * 2 * p * p;
        let mut out = Vec::with_capacity(grid_h * grid_w * patch_vals);
        for bh in 0..blocks_h {
            for bw in 0..blocks_w {
                for mh in 0..m {
                    let y0 = (bh * m + mh) * p;
                    for mw in 0..m {
                        let x0 = (bw * m + mw) * p;
                        for (c, channel_lut) in lut.iter().enumerate() {
                            for src in [s0, s1] {
                                for py in 0..p {
                                    let row = (y0 + py) * stride;
                                    for px in 0..p {
                                        let pixel = src[row + (x0 + px) * CHANNELS + c];
                                        out.push(channel_lut[usize::from(pixel)]);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        ([1, grid_h, grid_w], out)
    }
}

/// Computes a SHA-256 content digest for image/video frame cache keys.
#[must_use]
pub fn hash_bytes(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}

/// Selects up to `max_frames` monotonically increasing indices uniformly spanning `0..len`
/// (always including the first and last frame when `len > 1` and `max_frames >= 2`).
#[must_use]
pub fn uniform_sample_indices(len: usize, max_frames: usize) -> Vec<usize> {
    if len == 0 || max_frames == 0 {
        return Vec::new();
    }
    if len <= max_frames {
        return (0..len).collect();
    }
    if max_frames == 1 {
        return vec![0];
    }
    (0..max_frames)
        .map(|i| (i * (len - 1) + (max_frames - 1) / 2) / (max_frames - 1))
        .collect()
}

/// Composites an RGBA frame over solid white (matching Pillow `.convert("RGB")`).
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    reason = "composited channel value is guaranteed in 0..=255"
)]
pub fn rgba_to_rgb_white(rgba: &RgbaImage) -> RgbImage {
    RgbImage::from_fn(rgba.width(), rgba.height(), |x, y| {
        let p = rgba.get_pixel(x, y).0;
        let a = u32::from(p[3]);
        image::Rgb([0, 1, 2].map(|c| ((u32::from(p[c]) * a + 255 * (255 - a) + 127) / 255) as u8))
    })
}

/// Decodes an image to 8-bit RGB (EXIF-oriented, white-composited alpha matching PIL `.convert("RGB")`).
///
/// # Errors
///
/// Returns an error for invalid, unrecognized, or empty image data.
pub fn decode_rgb_plain(bytes: &[u8]) -> anyhow::Result<RgbImage> {
    let reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .context("reading the image header")?;
    match reader.format() {
        Some(ImageFormat::Png | ImageFormat::Jpeg | ImageFormat::WebP | ImageFormat::Gif) => {}
        Some(other) => bail!("unsupported image format {other:?}"),
        None => bail!("unrecognized image format"),
    }
    let mut decoder = reader.into_decoder().context("decoding the image")?;
    let orientation = decoder
        .orientation()
        .context("reading the image orientation")?;
    let mut image = DynamicImage::from_decoder(decoder).context("decoding the image")?;
    image.apply_orientation(orientation);
    ensure!(
        image.width() > 0 && image.height() > 0,
        "the image has no pixels"
    );
    Ok(if image.color().has_alpha() {
        rgba_to_rgb_white(&image.to_rgba8())
    } else {
        image.to_rgb8()
    })
}

/// Decodes to 8-bit RGB the way the reference processor sees the image: upright, first
/// frame, transparency composited onto the checkerboard.
fn decode_rgb(bytes: &[u8]) -> anyhow::Result<RgbImage> {
    let reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .context("reading the image header")?;
    match reader.format() {
        Some(ImageFormat::Png | ImageFormat::Jpeg | ImageFormat::WebP | ImageFormat::Gif) => {}
        Some(other) => bail!("unsupported image format {other:?}"),
        None => bail!("unrecognized image format"),
    }
    let mut decoder = reader.into_decoder().context("decoding the image")?;
    let orientation = decoder
        .orientation()
        .context("reading the image orientation")?;
    let mut image = DynamicImage::from_decoder(decoder).context("decoding the image")?;
    image.apply_orientation(orientation);
    ensure!(
        image.width() > 0 && image.height() > 0,
        "the image has no pixels"
    );
    Ok(if image.color().has_alpha() {
        composite(&image.to_rgba8())
    } else {
        image.to_rgb8()
    })
}

/// Composites onto the processor's checkerboard of 8-pixel squares, 204 and 153, in its
/// integer arithmetic. Opaque pixels keep their values.
fn composite(rgba: &RgbaImage) -> RgbImage {
    RgbImage::from_fn(rgba.width(), rgba.height(), |x, y| {
        let p = rgba.get_pixel(x, y).0;
        let bg: u32 = if (x / 8 + y / 8) % 2 == 0 { 204 } else { 153 };
        let a = u32::from(p[3]);
        image::Rgb([0, 1, 2].map(|c| ((u32::from(p[c]) * a + bg * (255 - a) + 127) / 255) as u8))
    })
}

/// The size an image of `w` x `h` shrinks to under `max_pixels`, or `None` if it fits.
/// Keeps the aspect ratio and rounds both sides down.
#[expect(
    clippy::cast_sign_loss,
    reason = "Image dimensions and scale factor are strictly positive."
)]
fn limited_size(w: usize, h: usize, max_pixels: usize) -> Option<(usize, usize)> {
    if w * h <= max_pixels {
        return None;
    }
    let s = (max_pixels as f64 / (w * h) as f64).sqrt();
    let mut nw = ((w as f64 * s).floor() as usize).max(1);
    let mut nh = ((h as f64 * s).floor() as usize).max(1);
    while nw * nh > max_pixels {
        if nw >= nh {
            nw -= 1;
        } else {
            nh -= 1;
        }
    }
    Some((nw, nh))
}

/// Pads to whole tokens, normalizes and emits the patch rows in encoder order.
#[expect(
    clippy::many_single_char_names,
    reason = "Standard 2D image/patch coordinate indices (w, h, p, m, x, y, c)."
)]
fn patchify(cfg: &VisionConfig, rgb: &RgbImage) -> ([usize; 3], Vec<f32>) {
    let (w, h) = (rgb.width() as usize, rgb.height() as usize);
    let (p, m) = (cfg.patch_size, cfg.merge_size);
    let token = cfg.token_size();
    let rows = h.div_ceil(token);
    let cols = w.div_ceil(token);
    // Every 8-bit value per channel, and the padding value -1, normalized as Transformers
    // does: (v - mean) / std in F32.
    let mut lut = [[0f32; 256]; 3];
    for (c, table) in lut.iter_mut().enumerate() {
        for (v, out) in table.iter_mut().enumerate() {
            *out = (v as f32 - cfg.mean[c]) / cfg.std[c];
        }
    }
    let pad = [0, 1, 2].map(|c| (-1.0 - cfg.mean[c]) / cfg.std[c]);
    let raw = rgb.as_raw();
    let mut patches = Vec::with_capacity(rows * cols * m * m * cfg.patch_len());
    for tr in 0..rows {
        for tc in 0..cols {
            for sr in 0..m {
                for sc in 0..m {
                    let y0 = tr * token + sr * p;
                    let x0 = tc * token + sc * p;
                    for y in y0..y0 + p {
                        for x in x0..x0 + p {
                            if y < h && x < w {
                                let i = (y * w + x) * CHANNELS;
                                patches.extend((0..CHANNELS).map(|c| lut[c][raw[i + c] as usize]));
                            } else {
                                patches.extend_from_slice(&pad);
                            }
                        }
                    }
                }
            }
        }
    }
    ([1, rows * m, cols * m], patches)
}

/// PIL's `Image.resize(size, Image.BICUBIC)` for 8-bit RGB, ported from Pillow's
/// `Resample.c` so the output is identical: separable passes, horizontal first, with
/// coefficients computed in F64 and rounded to 22-bit fixed point.
fn resize_bicubic(src: &RgbImage, out_w: usize, out_h: usize) -> RgbImage {
    let (in_w, in_h) = (src.width() as usize, src.height() as usize);
    let horizontal = Coeffs::new(in_w, out_w);
    let vertical = Coeffs::new(in_h, out_h);
    // Horizontal pass over every row, then vertical. Pillow restricts the first pass to the
    // rows the second one reads, which gives the same values.
    let raw = src.as_raw();
    let mut tmp = vec![0u8; out_w * in_h * CHANNELS];
    for y in 0..in_h {
        let row = &raw[y * in_w * CHANNELS..(y + 1) * in_w * CHANNELS];
        for x in 0..out_w {
            let (start, k) = horizontal.taps(x);
            for c in 0..CHANNELS {
                let mut ss = 1i64 << (PRECISION_BITS - 1);
                for (j, &kj) in k.iter().enumerate() {
                    ss += i64::from(row[(start + j) * CHANNELS + c]) * i64::from(kj);
                }
                tmp[(y * out_w + x) * CHANNELS + c] = clip8(ss);
            }
        }
    }
    let mut out = vec![0u8; out_w * out_h * CHANNELS];
    let stride = out_w * CHANNELS;
    for y in 0..out_h {
        let (start, k) = vertical.taps(y);
        for i in 0..stride {
            let mut ss = 1i64 << (PRECISION_BITS - 1);
            for (j, &kj) in k.iter().enumerate() {
                ss += i64::from(tmp[(start + j) * stride + i]) * i64::from(kj);
            }
            out[y * stride + i] = clip8(ss);
        }
    }
    RgbImage::from_raw(out_w as u32, out_h as u32, out).expect("buffer matches the size")
}

/// Pillow's fixed-point fraction bits for 8-bit images: `32 - 8 - 2`.
const PRECISION_BITS: u32 = 22;

#[expect(
    clippy::cast_sign_loss,
    reason = "Value is clamped to [0, 255] before casting to u8."
)]
fn clip8(ss: i64) -> u8 {
    (ss >> PRECISION_BITS).clamp(0, 255) as u8
}

/// Pillow's bicubic kernel, a = -0.5, support 2.
fn bicubic(x: f64) -> f64 {
    const A: f64 = -0.5;
    let x = x.abs();
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * A
    } else {
        0.0
    }
}

/// One axis's taps, as Pillow's `precompute_coeffs` and `normalize_coeffs_8bpc` make them.
struct Coeffs {
    ksize: usize,
    /// First input index and tap count per output index.
    bounds: Vec<(usize, usize)>,
    /// `ksize` fixed-point weights per output index.
    k: Vec<i32>,
}

impl Coeffs {
    #[expect(
        clippy::cast_sign_loss,
        clippy::cast_possible_wrap,
        reason = "Port of Pillow Resample.c fixed-point filter coefficient bounds."
    )]
    fn new(in_size: usize, out_size: usize) -> Self {
        let scale = in_size as f64 / out_size as f64;
        let filterscale = scale.max(1.0);
        let support = 2.0 * filterscale;
        let ksize = support.ceil() as usize * 2 + 1;
        let mut bounds = Vec::with_capacity(out_size);
        let mut k = vec![0i32; out_size * ksize];
        let mut weights = vec![0f64; ksize];
        for xx in 0..out_size {
            let center = (xx as f64 + 0.5) * scale;
            let ss = 1.0 / filterscale;
            // C casts truncate toward zero.
            let xmin = ((center - support + 0.5) as i64).max(0) as usize;
            let xmax = ((center + support + 0.5) as i64).min(in_size as i64) as usize - xmin;
            let mut ww = 0.0;
            for (x, w) in weights.iter_mut().enumerate().take(xmax) {
                *w = bicubic(((x + xmin) as f64 - center + 0.5) * ss);
                ww += *w;
            }
            for (x, w) in weights.iter().enumerate().take(xmax) {
                let w = if ww == 0.0 { *w } else { w / ww };
                let fixed = w * f64::from(1u32 << PRECISION_BITS);
                k[xx * ksize + x] = if w < 0.0 {
                    (-0.5 + fixed) as i32
                } else {
                    (0.5 + fixed) as i32
                };
            }
            bounds.push((xmin, xmax));
        }
        Self { ksize, bounds, k }
    }

    fn taps(&self, i: usize) -> (usize, &[i32]) {
        let (start, n) = self.bounds[i];
        (start, &self.k[i * self.ksize..i * self.ksize + n])
    }
}

#[cfg(test)]
mod tests {
    use std::{fmt::Write as _, path::PathBuf};

    use super::*;

    fn fixtures() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../reference/fixtures/vision")
    }

    /// The checkpoint's settings, from the copies of its config files in the fixtures.
    fn config() -> VisionConfig {
        let dir = fixtures().join("config");
        VisionConfig::load(&dir).unwrap()
    }

    #[derive(Deserialize)]
    struct Meta {
        file: String,
        file_sha256: String,
        resized: Option<[usize; 2]>,
        max_pixels: usize,
        grid: [usize; 3],
        tokens: usize,
        patches: usize,
        patches_sha256: String,
    }

    fn meta(name: &str) -> Meta {
        let text = fs::read_to_string(fixtures().join(format!("{name}.json"))).unwrap();
        serde_json::from_str(&text).unwrap()
    }

    fn hex(bytes: &[u8]) -> String {
        bytes.iter().fold(String::new(), |mut s, b| {
            write!(s, "{b:02x}").unwrap();
            s
        })
    }

    fn patches_sha256(patches: &[f32]) -> String {
        let mut h = Sha256::new();
        for v in patches {
            h.update(v.to_le_bytes());
        }
        hex(&h.finalize())
    }

    /// The RGB pixels the reference processor normalized, after its decode, composite and
    /// resize.
    fn reference_rgb(name: &str) -> RgbImage {
        image::open(fixtures().join(format!("{name}.rgb.png")))
            .unwrap()
            .to_rgb8()
    }

    const NAMES: [&str; 6] = ["tiny", "square", "screenshot", "tall", "alpha", "huge"];
    /// Decoded exactly as PIL decodes them. The `image` crate's WebP decoder matches
    /// libwebp even for lossy WebP; only JPEG differs.
    const EXACT: [&str; 5] = ["tiny", "square", "tall", "alpha", "huge"];

    #[test]
    fn config_matches_checkpoint() {
        let cfg = config();
        assert_eq!(cfg.hidden_size, 1024);
        assert_eq!(cfg.num_hidden_layers, 23);
        assert_eq!(cfg.intermediate_size, 4096);
        assert_eq!(cfg.patch_len(), 1200);
        assert_eq!(cfg.token_size(), 40);
        assert_eq!(cfg.text_hidden_size, 2304);
        assert_eq!(cfg.mean, [127.5; 3]);
        assert_eq!(cfg.std, [127.5; 3]);
        assert_eq!(
            (cfg.content_image_id, cfg.image_token_id, cfg.end_message_id),
            (200_005, 200_054, 200_010)
        );
    }

    /// Patch order and normalization: patching the reference's own RGB pixels gives the
    /// reference's patches bit for bit.
    #[test]
    fn patches_match_reference_bit_for_bit() {
        let cfg = config();
        for name in ["tiny", "alpha", "tall", "screenshot"] {
            let m = meta(name);
            let (grid, patches) = patchify(&cfg, &reference_rgb(name));
            assert_eq!(grid, m.grid, "{name}");
            assert_eq!(patches.len(), m.patches * cfg.patch_len(), "{name}");
            assert_eq!(patches_sha256(&patches), m.patches_sha256, "{name}");
        }
    }

    /// The tiny image's patch values, checked one by one.
    #[test]
    fn tiny_patch_values() {
        let cfg = config();
        let bytes = fs::read(fixtures().join("tiny.safetensors")).unwrap();
        let st = safetensors::SafeTensors::deserialize(&bytes).unwrap();
        let t = st.tensor("patches").unwrap();
        assert_eq!(t.shape(), [4, 1200]);
        let want: Vec<f32> = t
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        let m = meta("tiny");
        let image = prepare(&cfg, &fs::read(fixtures().join(&m.file)).unwrap()).unwrap();
        assert_eq!(image.patches, want);
        // A pixel at (y, x) = (1, 2), channel G: first patch, offset (1 * 20 + 2) * 3 + 1.
        let v = reference_rgb("tiny").get_pixel(2, 1).0[1];
        assert_eq!(
            image.patches[(20 + 2) * 3 + 1],
            (f32::from(v) - 127.5) / 127.5
        );
        // Padding fills the rest: -1 on the 0 to 255 scale.
        assert_eq!(*image.patches.last().unwrap(), -128.5 / 127.5);
    }

    /// The whole pipeline from the encoded file: exact for PNG, GIF and WebP, and within a
    /// few levels for JPEG, where zune-jpeg and libjpeg-turbo differ.
    #[test]
    fn prepare_matches_reference() {
        let cfg = config();
        for name in NAMES {
            let m = meta(name);
            let bytes = fs::read(fixtures().join(&m.file)).unwrap();
            let image = prepare_with_max_pixels(&cfg, &bytes, m.max_pixels).unwrap();
            assert_eq!(hex(&image.hash), m.file_sha256, "{name}");
            assert_eq!(image.grid, m.grid, "{name}");
            assert_eq!(image.tokens(), m.tokens, "{name}");
            assert_eq!(image.num_patches(), m.patches, "{name}");
            if EXACT.contains(&name) {
                assert_eq!(patches_sha256(&image.patches), m.patches_sha256, "{name}");
                continue;
            }
            // JPEG: compare decoded levels with the reference's.
            let want = reference_rgb(name);
            let got = decode_rgb(&bytes).unwrap();
            assert!(m.resized.is_none());
            assert_eq!(got.dimensions(), want.dimensions(), "{name}");
            let diffs: Vec<u8> = got
                .as_raw()
                .iter()
                .zip(want.as_raw())
                .map(|(a, b)| a.abs_diff(*b))
                .collect();
            let max = *diffs.iter().max().unwrap();
            let mean = diffs.iter().map(|&d| f64::from(d)).sum::<f64>() / diffs.len() as f64;
            eprintln!("{name}: decoded levels differ from PIL by at most {max}, mean {mean:.4}");
            assert!(
                max <= LOSSY_MAX_LEVELS && mean <= LOSSY_MEAN_LEVELS,
                "{name}: {max} {mean}"
            );
        }
    }

    /// Bounds for JPEG against PIL, in 0 to 255 levels. The screenshot measures 4 and 0.041.
    const LOSSY_MAX_LEVELS: u8 = 6;
    const LOSSY_MEAN_LEVELS: f64 = 0.1;

    #[test]
    fn resize_matches_pil() {
        let m = meta("huge");
        let [w, h] = m.resized.unwrap();
        assert_eq!(limited_size(3000, 2000, m.max_pixels), Some((w, h)));
        let src = image::open(fixtures().join(&m.file)).unwrap().to_rgb8();
        let (grid, patches) = patchify(&config(), &resize_bicubic(&src, w, h));
        assert_eq!(grid, m.grid);
        assert_eq!(patches_sha256(&patches), m.patches_sha256);
    }

    #[test]
    fn size_limit() {
        assert_eq!(limited_size(1920, 1080, DEFAULT_MAX_PIXELS), None);
        assert_eq!(
            limited_size(1921, 1080, DEFAULT_MAX_PIXELS),
            Some((1920, 1079))
        );
        assert_eq!(limited_size(100_000, 1, 1000), Some((1000, 1)));
        for (w, h, max) in [(3000, 2000, 2_073_600), (4000, 3, 999), (7, 7, 48)] {
            let (nw, nh) = limited_size(w, h, max).unwrap();
            assert!(nw * nh <= max && nw >= 1 && nh >= 1, "{w}x{h} -> {nw}x{nh}");
        }
    }

    #[test]
    fn token_counts() {
        let cfg = config();
        let cases = [
            ((1, 1), 1),
            ((40, 40), 1),
            ((41, 40), 2),
            ((7, 5), 1),
            ((1024, 1024), 676),
            ((1920, 1080), 1296),
            ((360, 1500), 342),
            ((333, 217), 54),
        ];
        for ((w, h), tokens) in cases {
            let (grid, patches) = patchify(&cfg, &RgbImage::new(w, h));
            let image = PreparedImage {
                grid,
                patches,
                hash: [0; 32],
            };
            assert_eq!(image.tokens(), tokens, "{w}x{h}");
            assert_eq!(image.patches.len(), image.num_patches() * 1200);
            let ids = prompt_tokens(&cfg, &image);
            assert_eq!(ids.len(), tokens + 2);
            assert_eq!(ids[0], 200_005);
            assert_eq!(*ids.last().unwrap(), 200_010);
            assert!(ids[1..=tokens].iter().all(|&id| id == 200_054));
        }
    }

    #[test]
    fn composite_matches_processor() {
        let mut rgba = RgbaImage::new(16, 9);
        rgba.put_pixel(0, 0, image::Rgba([10, 20, 30, 255]));
        rgba.put_pixel(8, 0, image::Rgba([10, 20, 30, 0]));
        rgba.put_pixel(9, 8, image::Rgba([255, 0, 100, 128]));
        let rgb = composite(&rgba);
        assert_eq!(rgb.get_pixel(0, 0).0, [10, 20, 30]);
        assert_eq!(rgb.get_pixel(8, 0).0, [153; 3]);
        assert_eq!(rgb.get_pixel(1, 1).0, [204; 3]);
        // (255 * 128 + 204 * 127 + 127) / 255 = 230, (204 * 127 + 127) / 255 = 102,
        // (100 * 128 + 204 * 127 + 127) / 255 = 152.
        assert_eq!(rgb.get_pixel(9, 8).0, [230, 102, 152]);
    }

    #[test]
    fn rejects_other_formats() {
        let cfg = config();
        assert!(prepare(&cfg, b"not an image").is_err());
        let mut bmp = b"BM".to_vec();
        bmp.resize(64, 0);
        let err = prepare(&cfg, &bmp).unwrap_err();
        assert!(err.to_string().contains("unsupported"), "{err}");
    }

    fn qwen4_proc() -> Qwen4VisionProcessor {
        Qwen4VisionProcessor {
            patch_size: 16,
            temporal_patch_size: 2,
            merge_size: 2,
            min_pixels: 4096,
            max_pixels: 1_048_576,
            video_min_pixels: 4096,
            video_max_pixels: 25_165_824,
            mean: [0.5, 0.5, 0.5],
            std: [0.5, 0.5, 0.5],
            vision_start_id: 248_053,
            vision_end_id: 248_054,
            image_token_id: 248_056,
            video_token_id: 248_057,
        }
    }

    fn encode_rgb_png(img: &RgbImage) -> Vec<u8> {
        let mut out = Vec::new();
        img.write_to(&mut Cursor::new(&mut out), ImageFormat::Png)
            .expect("encode png");
        out
    }

    #[test]
    fn qwen4_smart_resize_respects_bounds_and_factor() {
        // Exact multiple of 32 within bounds stays unchanged.
        assert_eq!(
            Qwen4VisionProcessor::smart_resize(320, 320, 32, 65_536, 16_777_216).unwrap(),
            (320, 320)
        );
        // Very small image scales up to at least min_pixels and multiples of 32.
        let (w, h) = Qwen4VisionProcessor::smart_resize(32, 32, 32, 65_536, 16_777_216).unwrap();
        assert_eq!(w % 32, 0);
        assert_eq!(h % 32, 0);
        assert!(w * h >= 65_536);
        // Oversized image scales down to at most max_pixels and multiples of 32.
        let (w, h) = Qwen4VisionProcessor::smart_resize(4000, 3000, 32, 4096, 1_048_576).unwrap();
        assert_eq!(w % 32, 0);
        assert_eq!(h % 32, 0);
        assert!(w * h <= 1_048_576);
        // Extreme aspect ratio (>200:1) is rejected.
        assert!(Qwen4VisionProcessor::smart_resize(20_000, 10, 32, 4096, 1_048_576).is_err());
    }

    #[test]
    fn qwen4_prepare_image_and_video_patch_layout() {
        let proc = qwen4_proc();
        // 64x64 image -> grid [1, 4, 4] (16 patches, 4 merged tokens).
        let mut f0 = RgbImage::new(64, 64);
        let mut f1 = RgbImage::new(64, 64);
        for y in 0..64u32 {
            for x in 0..64u32 {
                f0.put_pixel(x, y, image::Rgb([(x * 4) as u8, (y * 4) as u8, 128]));
                f1.put_pixel(x, y, image::Rgb([255, 0, 64]));
            }
        }
        let png0 = encode_rgb_png(&f0);
        let png1 = encode_rgb_png(&f1);

        let img = proc.prepare_image(&png0).unwrap();
        assert_eq!(img.grid, [1, 4, 4]);
        assert_eq!(img.tokens(), 4);
        assert_eq!(img.patches.len(), 16 * 1536);
        let ids = proc.prompt_tokens(&img);
        assert_eq!(
            ids,
            vec![248_053, 248_056, 248_056, 248_056, 248_056, 248_054]
        );

        // Verify merge-block order (bh, bw, mh, mw) and per-patch (c, dt, py, px):
        // patch index 5 = block (bh=0, bw=1), sub-patch (mh=0, mw=1) -> top-left pixel (x=48, y=0).
        // Channel 0 (R), dt=0, py=0, px=0: pixel R = 48*4 = 192 -> (192/255 - 0.5) / 0.5.
        let p5 = &img.patches[5 * 1536..(5 + 1) * 1536];
        let want_r = (192.0f32 / 255.0 - 0.5) * 2.0;
        assert!((p5[0] - want_r).abs() < 1e-6);
        // For single image, dt=1 duplicates dt=0.
        assert!((p5[256] - want_r).abs() < 1e-6);

        // Video with 3 frames -> 2 temporal pairs: (f0, f1) and (f0, f0).
        let frames = proc
            .prepare_video_frames(&[png0.clone(), png1.clone(), png0.clone()], 65_536)
            .unwrap();
        assert_eq!(frames.len(), 2);
        assert_eq!(frames[0].grid, [1, 4, 4]);
        let v_ids = proc.video_frame_tokens(&frames[0]);
        assert_eq!(
            v_ids,
            vec![248_053, 248_057, 248_057, 248_057, 248_057, 248_054]
        );
        // In pair 0, dt=0 comes from f0 (R=192 at x=48,y=0) and dt=1 comes from f1 (R=255 -> 1.0).
        let vp5 = &frames[0].patches[5 * 1536..(5 + 1) * 1536];
        assert!((vp5[0] - want_r).abs() < 1e-6);
        assert!((vp5[256] - 1.0).abs() < 1e-6);
        // Channel 1 (G) of f1 is 0 -> -1.0 at offset c=1, dt=1 -> 1*512 + 256 = 768.
        assert!((vp5[768] + 1.0).abs() < 1e-6);

        // Direct RGB frame path must match PNG-decoded path bit-for-bit.
        let rgb_frames = proc
            .prepare_video_rgb_frames(
                &[
                    (f0.clone(), hash_bytes(&png0)),
                    (f1, hash_bytes(&png1)),
                    (f0, hash_bytes(&png0)),
                ],
                65_536,
            )
            .unwrap();
        assert_eq!(rgb_frames.len(), frames.len());
        assert_eq!(rgb_frames[0].patches, frames[0].patches);
        assert_eq!(rgb_frames[1].patches, frames[1].patches);
    }

    #[test]
    fn uniform_sample_indices_spans_timeline() {
        assert_eq!(uniform_sample_indices(0, 4), Vec::<usize>::new());
        assert_eq!(uniform_sample_indices(5, 0), Vec::<usize>::new());
        assert_eq!(uniform_sample_indices(4, 8), vec![0, 1, 2, 3]);
        assert_eq!(uniform_sample_indices(10, 1), vec![0]);
        assert_eq!(uniform_sample_indices(10, 2), vec![0, 9]);
        let sampled = uniform_sample_indices(10, 4);
        assert_eq!(sampled.len(), 4);
        assert_eq!(sampled[0], 0);
        assert_eq!(*sampled.last().unwrap(), 9);
        assert!(sampled.windows(2).all(|w| w[0] < w[1]));
    }
}
