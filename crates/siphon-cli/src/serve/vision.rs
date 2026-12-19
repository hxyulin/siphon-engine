//! Image input with `--vision`: content parts to image bytes, the limits on images, and the
//! prefix cache key of a prompt with images.
//!
//! An image arrives inline, base64 in a `data:` URL (OpenAI) or a `base64` source
//! (Anthropic). The server fetches no URLs. Before decoding, it reads the image's format
//! and size from its header and refuses anything but PNG, JPEG, WebP and GIF, and images of
//! more than [`MAX_DECODE_PIXELS`], so a small file that decodes to a huge image costs
//! nothing. Preprocessing ([`siphon::vision::prepare`]) shrinks an image of more than
//! `--max-image-pixels` to fit, keeping its aspect ratio, and pads its sides to whole image
//! tokens of 40 pixels. An image so narrow or wide that it still takes more tokens than
//! [`siphon::memory::max_image_tokens`] allows is refused.
//!
//! Each image becomes `<|content_image|>`, one `<|unused_200054|>` placeholder per image
//! token and `<|end_message|>`, after its message's header, where the chat template puts
//! it. Prefill writes the vision tower's rows over the placeholders' embeddings.

#[cfg(not(all(feature = "ffmpeg", target_os = "linux")))]
use std::{
    fs,
    io::ErrorKind,
    path::PathBuf,
    process::Command,
    sync::atomic::{AtomicU64, Ordering},
};
use std::{io::Cursor, path::Path, sync::Arc};

use base64::{
    Engine as _, alphabet,
    engine::{DecodePaddingMode, GeneralPurpose, GeneralPurposeConfig},
};
use image::{AnimationDecoder as _, ImageFormat, ImageReader, RgbImage, codecs::gif::GifDecoder};
use serde_json::Value;
use siphon::{
    memory,
    muse_glimmer_vision::{
        MuseGlimmerVisionConfig, prepare_muse_glimmer_image,
        prompt_tokens_for_count as mg_prompt_tokens_for_count,
    },
    vision::{
        self, PreparedImage, Qwen4VisionProcessor, VisionConfig, decode_rgb_plain, hash_bytes,
        rgba_to_rgb_white, uniform_sample_indices,
    },
};

use crate::serve::invalid::InvalidRequest;

/// Images a request may send unless `--max-images` says otherwise.
pub const DEFAULT_MAX_IMAGES: usize = 16;

/// Video frames a request may sample across video inputs unless `--max-video-frames` says
/// otherwise. Longer clips are uniformly subsampled to this count instead of being rejected.
pub const DEFAULT_MAX_VIDEO_FRAMES: usize = 64;

/// Maximum pixels per video frame unless `--max-video-pixels` says otherwise (`512x512`).
pub const DEFAULT_MAX_VIDEO_PIXELS: usize = 262_144;

/// Total visual pixel budget across all temporal pairs of one video (~8,192 visual tokens).
const TOTAL_VIDEO_PIXEL_BUDGET: usize = 8_388_608;

/// Pixels of the largest image the server decodes, before shrinking it: 50 megapixels,
/// 150 MB as RGB.
pub const MAX_DECODE_PIXELS: usize = 50_000_000;

/// Request body bytes each image may add: a file of 15 MB in base64.
const IMAGE_BODY_BYTES: usize = 20 << 20;

/// Minimum request body allowance when `--vision` is active so inline video containers fit.
const VIDEO_BODY_BYTES: usize = 96 << 20;

/// Largest decoded inline video container accepted for `ffmpeg` extraction (64 MiB).
const MAX_VIDEO_CONTAINER_BYTES: usize = 64 << 20;

/// Changes when the server's image preprocessing changes what an image's rows hold, so that
/// prefix cache entries saved to `--cache-dir` before then never match.
const KEY_VERSION: u32 = 1;

/// Key ids start here, above every token id, so a key run never equals a token.
const KEY_BASE: u32 = 0x8000_0000;

/// Base64 with or without padding, as clients send it.
const BASE64: GeneralPurpose = GeneralPurpose::new(
    &alphabet::STANDARD,
    GeneralPurposeConfig::new().with_decode_padding_mode(DecodePaddingMode::Indifferent),
);

/// One prepared video temporal frame: `(prepared_patches, prompt_token_ids, first_placeholder_offset)`.
pub type PreparedVideoFrame = (PreparedImage, Vec<u32>, usize);

/// What the server needs from image (and optional video) preprocessing: the checkpoint's,
/// or a stand-in in tests.
pub trait Preprocess: Send + Sync {
    fn prepare(&self, bytes: &[u8]) -> anyhow::Result<PreparedImage>;
    /// The ids one image takes in a prompt, markers included.
    fn prompt_tokens(&self, image: &PreparedImage) -> Vec<u32>;
    /// Preprocesses decoded RGB video frames `(rgb, content_hash)` into temporal frame pairs.
    /// Returns `Ok(None)` for models that do not support video inputs.
    fn prepare_video_rgb(
        &self,
        _frames: &[(RgbImage, [u8; 32])],
        _max_pixels_per_frame: usize,
    ) -> anyhow::Result<Option<Vec<PreparedVideoFrame>>> {
        Ok(None)
    }
}

impl Preprocess for VisionConfig {
    fn prepare(&self, bytes: &[u8]) -> anyhow::Result<PreparedImage> {
        vision::prepare(self, bytes)
    }

    fn prompt_tokens(&self, image: &PreparedImage) -> Vec<u32> {
        vision::prompt_tokens(self, image)
    }
}

impl Preprocess for Qwen4VisionProcessor {
    fn prepare(&self, bytes: &[u8]) -> anyhow::Result<PreparedImage> {
        self.prepare_image(bytes)
    }

    fn prompt_tokens(&self, image: &PreparedImage) -> Vec<u32> {
        Self::prompt_tokens(self, image)
    }

    fn prepare_video_rgb(
        &self,
        frames: &[(RgbImage, [u8; 32])],
        max_pixels_per_frame: usize,
    ) -> anyhow::Result<Option<Vec<PreparedVideoFrame>>> {
        let prepared = self.prepare_video_rgb_frames(frames, max_pixels_per_frame)?;
        let out = prepared
            .into_iter()
            .map(|frame| {
                let ids = self.video_frame_tokens(&frame);
                (frame, ids, 1)
            })
            .collect();
        Ok(Some(out))
    }
}

impl Preprocess for MuseGlimmerVisionConfig {
    fn prepare(&self, bytes: &[u8]) -> anyhow::Result<PreparedImage> {
        Ok(prepare_muse_glimmer_image(self, bytes, self.max_pixels)?.into_prepared_image())
    }

    fn prompt_tokens(&self, image: &PreparedImage) -> Vec<u32> {
        mg_prompt_tokens_for_count(self, image.tokens())
    }
}

/// Architecture-dispatched multimodal vision preprocessor (`--vision`).
#[derive(Debug, Clone)]
pub enum VisionProcessor {
    Inkling(VisionConfig),
    Qwen4(Qwen4VisionProcessor),
    MuseGlimmer(MuseGlimmerVisionConfig),
}

impl VisionProcessor {
    /// Loads the appropriate vision preprocessor for `model_dir` by inspecting `config.json`'s
    /// `model_type` (`"muse_glimmer"`, `"qwen4_moe"` / `"qwen3_vl"`, or Inkling default).
    pub fn load(model_dir: &Path, max_pixels: usize) -> anyhow::Result<Self> {
        let cfg_path = model_dir.join("config.json");
        let model_type = std::fs::read_to_string(&cfg_path)
            .ok()
            .and_then(|s| serde_json::from_str::<Value>(&s).ok())
            .and_then(|v| {
                v.get("model_type")
                    .and_then(Value::as_str)
                    .map(str::to_owned)
            });
        match model_type.as_deref() {
            Some("muse_glimmer") => {
                let cfg = MuseGlimmerVisionConfig::load(model_dir)?.with_max_pixels(max_pixels);
                Ok(Self::MuseGlimmer(cfg))
            }
            Some("qwen4_moe" | "qwen3_vl" | "qwen3_vl_moe" | "qwen2_5_vl") => Ok(Self::Qwen4(
                Qwen4VisionProcessor::load(model_dir, max_pixels)?,
            )),
            _ => {
                let mut cfg = VisionConfig::load(model_dir)?;
                cfg.max_pixels = max_pixels;
                Ok(Self::Inkling(cfg))
            }
        }
    }

    /// Side length in pixels of one merged visual token (`40` Inkling, `32` Qwen 4, `28` Muse Glimmer).
    #[must_use]
    pub const fn token_pixels(&self) -> usize {
        match self {
            Self::Inkling(c) => c.patch_size * c.merge_size,
            Self::Qwen4(p) => p.token_size(),
            Self::MuseGlimmer(c) => c.token_size(),
        }
    }

    /// Image placeholder token ID repeated once per merged visual token.
    #[must_use]
    pub const fn placeholder_token_id(&self) -> u32 {
        match self {
            Self::Inkling(c) => c.image_token_id,
            Self::Qwen4(p) => p.image_token_id,
            Self::MuseGlimmer(c) => c.image_token_id,
        }
    }

    /// Effective maximum pixel budget applied during preprocessing.
    #[must_use]
    pub const fn max_pixels(&self) -> usize {
        match self {
            Self::Inkling(c) => c.max_pixels,
            Self::Qwen4(p) => p.max_pixels,
            Self::MuseGlimmer(c) => c.max_pixels,
        }
    }
}

impl Preprocess for VisionProcessor {
    fn prepare(&self, bytes: &[u8]) -> anyhow::Result<PreparedImage> {
        match self {
            Self::Inkling(c) => c.prepare(bytes),
            Self::Qwen4(p) => p.prepare(bytes),
            Self::MuseGlimmer(c) => c.prepare(bytes),
        }
    }

    fn prompt_tokens(&self, image: &PreparedImage) -> Vec<u32> {
        match self {
            Self::Inkling(c) => c.prompt_tokens(image),
            Self::Qwen4(p) => p.prompt_tokens(image),
            Self::MuseGlimmer(c) => c.prompt_tokens(image),
        }
    }

    fn prepare_video_rgb(
        &self,
        frames: &[(RgbImage, [u8; 32])],
        max_pixels_per_frame: usize,
    ) -> anyhow::Result<Option<Vec<PreparedVideoFrame>>> {
        match self {
            Self::Qwen4(p) => p.prepare_video_rgb(frames, max_pixels_per_frame),
            Self::Inkling(_) | Self::MuseGlimmer(_) => Ok(None),
        }
    }
}

/// An image of a prompt.
#[derive(Debug)]
pub struct PromptImage {
    /// The prompt position of its first placeholder.
    pub offset: usize,
    pub image: PreparedImage,
}

impl PromptImage {
    /// The prompt positions of its placeholders.
    pub fn positions(&self) -> std::ops::Range<usize> {
        self.offset..self.offset + self.image.tokens()
    }
}

/// `--vision`'s image and video handling.
pub struct Vision {
    preprocess: Box<dyn Preprocess>,
    /// Pixels on each side of the square one image token covers: 40 (Inkling) or 32 (Qwen 4).
    token_pixels: usize,
    /// `<|unused_200054|>` or `<|image_pad|>`.
    placeholder: u32,
    /// `--max-image-pixels`: preprocessing shrinks larger images to this.
    max_pixels: usize,
    max_images: usize,
    /// `--max-video-frames`: maximum sampled frames across video parts in one request.
    max_video_frames: usize,
    /// `--max-video-pixels`: maximum pixels per video frame.
    max_video_pixels: usize,
    /// Mixed into the key ids, so that entries saved under another pixel limit or
    /// preprocessing never serve a prompt.
    salt: u32,
}

impl Vision {
    /// `max_pixels` must be what `preprocess` shrinks images to.
    pub fn new(
        preprocess: Box<dyn Preprocess>,
        token_pixels: usize,
        placeholder: u32,
        max_pixels: usize,
        max_images: usize,
    ) -> Self {
        let salt = [KEY_VERSION, max_pixels as u32]
            .iter()
            .fold(0x811c_9dc5_u32, |h, &v| (h ^ v).wrapping_mul(0x0100_0193));
        Self {
            preprocess,
            token_pixels,
            placeholder,
            max_pixels,
            max_images,
            max_video_frames: DEFAULT_MAX_VIDEO_FRAMES,
            max_video_pixels: DEFAULT_MAX_VIDEO_PIXELS,
            salt,
        }
    }

    /// Builds a [`Vision`] frontend automatically from `model_dir`'s `config.json`
    /// (`model_type == "muse_glimmer"`, Qwen 4, or Inkling).
    pub fn load_for_dir(
        model_dir: &Path,
        max_pixels: usize,
        max_images: usize,
        max_video_frames: usize,
        max_video_pixels: usize,
    ) -> anyhow::Result<Self> {
        let proc = VisionProcessor::load(model_dir, max_pixels)?;
        let token_pixels = proc.token_pixels();
        let placeholder = proc.placeholder_token_id();
        let effective_max = proc.max_pixels();
        Ok(Self::new(
            Box::new(proc),
            token_pixels,
            placeholder,
            effective_max,
            max_images,
        )
        .with_video_limits(max_video_frames, max_video_pixels))
    }

    /// Configures per-request video frame count and per-frame pixel budgets.
    #[must_use]
    pub fn with_video_limits(mut self, max_video_frames: usize, max_video_pixels: usize) -> Self {
        self.max_video_frames = max_video_frames.max(1);
        self.max_video_pixels = max_video_pixels.max(vision::MIN_IMAGE_PIXELS);
        self
    }

    /// Image tokens of the largest image a request may send.
    pub fn max_image_tokens(&self) -> usize {
        memory::max_image_tokens(self.token_pixels, self.max_pixels)
    }

    /// Request body bytes the images and video of one request may add.
    pub fn body_bytes(&self) -> usize {
        (self.max_images * IMAGE_BODY_BYTES).max(VIDEO_BODY_BYTES)
    }

    /// The image of one content part, read and prepared, and the ids it takes in the
    /// prompt with the offset of its first placeholder among them.
    pub fn image(&self, part: &Value) -> Result<(PreparedImage, Vec<u32>, usize), InvalidRequest> {
        let bytes = image_bytes(part)?;
        let size = image_size(&bytes)?;
        let image = self
            .preprocess
            .prepare(&bytes)
            .map_err(|e| InvalidRequest::new(format!("the image could not be read: {e:#}")))?;
        let tokens = image.tokens();
        if tokens == 0 || tokens > self.max_image_tokens() {
            return Err(InvalidRequest::new(format!(
                "the {}x{} image takes {tokens} image tokens once shrunk to {} pixels; this \
                 server takes at most {}, so an image this narrow or wide does not fit",
                size.0,
                size.1,
                self.max_pixels,
                self.max_image_tokens()
            )));
        }
        let ids = self.preprocess.prompt_tokens(&image);
        let first = ids.iter().position(|&id| id == self.placeholder);
        let run = first.map_or(0, |f| {
            ids[f..]
                .iter()
                .take_while(|&&id| id == self.placeholder)
                .count()
        });
        let count = ids.iter().filter(|&&id| id == self.placeholder).count();
        match first {
            Some(first) if run == tokens && count == tokens => Ok((image, ids, first)),
            _ => Err(InvalidRequest::new(format!(
                "the image's prompt ids hold {count} placeholders, not one run of {tokens}"
            ))),
        }
    }

    /// The prefix cache key of `prompt` with `images`: the tokens, with each image's
    /// placeholders replaced by ids above every token id, from the image's hash. Placeholder
    /// `k` of an image takes 31 bits of the hash's word `k % 8`, so an image of 8 or more
    /// tokens is keyed by all 256 bits. `None` for a prompt without images, whose key is its
    /// tokens.
    pub fn cache_key(&self, prompt: &[u32], images: &[PromptImage]) -> Option<Vec<u32>> {
        if images.is_empty() {
            return None;
        }
        let mut key = prompt.to_vec();
        for image in images {
            let words: Vec<u32> = image
                .image
                .hash
                .as_chunks::<4>()
                .0
                .iter()
                .map(|w| u32::from_le_bytes(*w))
                .collect();
            for (k, id) in key[image.positions()].iter_mut().enumerate() {
                *id = KEY_BASE | ((words[k % words.len()] ^ self.salt) & !KEY_BASE);
            }
        }
        Some(key)
    }
}

/// The image's width and height from its header, if it is PNG, JPEG, WebP or GIF of at
/// most [`MAX_DECODE_PIXELS`].
fn image_size(bytes: &[u8]) -> Result<(u32, u32), InvalidRequest> {
    let reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| InvalidRequest::new(format!("the image could not be read: {e}")))?;
    if !matches!(
        reader.format(),
        Some(ImageFormat::Png | ImageFormat::Jpeg | ImageFormat::WebP | ImageFormat::Gif)
    ) {
        return Err(InvalidRequest::new(
            "the image is not PNG, JPEG, WebP or GIF",
        ));
    }
    let (width, height) = reader
        .into_dimensions()
        .map_err(|e| InvalidRequest::new(format!("the image's header could not be read: {e}")))?;
    let pixels = width as usize * height as usize;
    if pixels == 0 || pixels > MAX_DECODE_PIXELS {
        return Err(InvalidRequest::new(format!(
            "the image is {width}x{height} pixels; this server decodes at most \
             {MAX_DECODE_PIXELS}"
        )));
    }
    Ok((width, height))
}

/// Collects the images and video frames of one prompt as the chat template renders it.
pub struct Collector<'a> {
    vision: Option<&'a Vision>,
    pub images: Vec<PromptImage>,
    still_images: usize,
    video_frames_used: usize,
}

impl<'a> Collector<'a> {
    pub fn new(vision: Option<&'a Vision>) -> Self {
        Self {
            vision,
            images: Vec::new(),
            still_images: 0,
            video_frames_used: 0,
        }
    }

    /// The ids of an image part whose ids start at prompt position `at`.
    pub fn image(&mut self, part: &Value, at: usize) -> Result<Vec<u32>, InvalidRequest> {
        let Some(vision) = self.vision else {
            return Err(InvalidRequest::new(
                "image input is off on this server; start it with --vision to accept images",
            ));
        };
        if self.still_images >= vision.max_images {
            return Err(InvalidRequest::new(format!(
                "the request has more than {} images, the most this server takes; \
                 --max-images sets the limit",
                vision.max_images
            )));
        }
        let (image, ids, first) = vision.image(part)?;
        self.still_images += 1;
        self.images.push(PromptImage {
            offset: at + first,
            image,
        });
        Ok(ids)
    }

    /// The ids of a video content part (frame list, animated GIF, or inline video container
    /// decoded via `ffmpeg`) whose ids start at prompt position `at`, emitting `<{t:.1} seconds>`
    /// timestamps before each temporal frame pair.
    pub fn video(
        &mut self,
        part: &Value,
        at: usize,
        encode_text: &impl Fn(&str, &mut Vec<u32>),
    ) -> Result<Vec<u32>, InvalidRequest> {
        let Some(vision) = self.vision else {
            return Err(InvalidRequest::new(
                "video input is off on this server; start it with --vision to accept images and video",
            ));
        };
        let remaining_frames = vision
            .max_video_frames
            .saturating_sub(self.video_frames_used);
        if remaining_frames == 0 {
            return Err(InvalidRequest::new(format!(
                "the request exceeds the server's {} video frame limit; \
                 --max-video-frames sets the limit",
                vision.max_video_frames
            )));
        }
        let decoded = decode_video_frames(part, remaining_frames)?;
        if decoded.is_empty() {
            return Err(InvalidRequest::new("video contains no frames"));
        }
        let num_frames = decoded.len();
        let expected_pairs = num_frames.div_ceil(2);
        // Respect both per-frame `--max-video-pixels` and a sane total-video pixel budget so
        // long clips stay comfortably within context and VRAM limits.
        let budget_per_frame = TOTAL_VIDEO_PIXEL_BUDGET / expected_pairs.max(1);
        let per_frame_max = vision
            .max_video_pixels
            .min(vision.max_pixels)
            .min(budget_per_frame)
            .max(65_536.min(vision.max_video_pixels));
        let frame_timestamps: Vec<f64> = decoded.iter().map(|f| f.time_sec).collect();
        let rgb_frames: Vec<(RgbImage, [u8; 32])> =
            decoded.into_iter().map(|f| (f.rgb, f.hash)).collect();
        let prepared = vision
            .preprocess
            .prepare_video_rgb(&rgb_frames, per_frame_max)
            .map_err(|e| InvalidRequest::new(format!("the video frames could not be read: {e:#}")))?
            .ok_or_else(|| {
                InvalidRequest::new(
                    "video input is not supported by this model architecture; send images instead",
                )
            })?;
        self.video_frames_used += num_frames;
        let mut ids = Vec::new();
        for (idx, (frame, frame_ids, first)) in prepared.into_iter().enumerate() {
            let i0 = (idx * 2).min(frame_timestamps.len() - 1);
            let i1 = (idx * 2 + 1).min(frame_timestamps.len() - 1);
            let t_sec = f64::midpoint(frame_timestamps[i0], frame_timestamps[i1]);
            encode_text(&format!("<{t_sec:.1} seconds>"), &mut ids);
            let offset = at + ids.len() + first;
            ids.extend_from_slice(&frame_ids);
            self.images.push(PromptImage {
                offset,
                image: frame,
            });
        }
        Ok(ids)
    }
}

/// A prompt's images, shared by the jobs of its choices.
pub type Images = Arc<[PromptImage]>;

/// What the vision tower did for one job's prompt.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ImageStats {
    /// Images the tower encoded, and the milliseconds of GPU time the encodes took.
    pub encoded: usize,
    pub ms: f64,
    /// Images inside the prompt's prefix cache hit, which the tower did not encode.
    pub cached: usize,
}

/// The bytes of an image content part: OpenAI's `image_url` and `input_image` with a
/// `data:` URL, or Anthropic's `image` with a `base64` source.
pub fn image_bytes(part: &Value) -> Result<Vec<u8>, InvalidRequest> {
    if let Some(source) = part.get("source") {
        return anthropic_source(source);
    }
    let url = ["image_url", "image", "url"]
        .iter()
        .find_map(|key| part.get(*key))
        .map(|v| match v {
            Value::Object(o) => o.get("url").unwrap_or(&Value::Null),
            other => other,
        })
        .and_then(Value::as_str)
        .ok_or_else(|| {
            InvalidRequest::missing("image_url.url", "a data:image/...;base64,... URL string")
        })?;
    data_url(url)
}

/// The bytes of a `data:image/...;base64,` URL.
fn data_url(url: &str) -> Result<Vec<u8>, InvalidRequest> {
    let Some(rest) = url.strip_prefix("data:") else {
        let what = if url.starts_with("http://") || url.starts_with("https://") {
            "this server does not fetch image URLs"
        } else {
            "an image URL must be a data: URL"
        };
        return Err(InvalidRequest::new(format!(
            "{what}, got {}; send the image inline as data:image/png;base64,...",
            crate::serve::invalid::quote(url)
        )));
    };
    let (header, data) = rest
        .split_once(',')
        .ok_or_else(|| InvalidRequest::new("the image's data: URL has no comma"))?;
    let Some(media_type) = header.strip_suffix(";base64") else {
        return Err(InvalidRequest::new("the image's data: URL must be base64"));
    };
    check_media_type(media_type)?;
    decode(data)
}

/// The bytes of an Anthropic image source.
fn anthropic_source(source: &Value) -> Result<Vec<u8>, InvalidRequest> {
    match source.get("type").and_then(Value::as_str) {
        Some("base64") => {
            let media_type = source
                .get("media_type")
                .and_then(Value::as_str)
                .unwrap_or("");
            check_media_type(media_type)?;
            let data = source.get("data").and_then(Value::as_str).ok_or_else(|| {
                InvalidRequest::missing("source.data", "the image's base64 string")
            })?;
            decode(data)
        }
        Some("url") => Err(InvalidRequest::field(
            "source.type",
            "\"url\" is not supported: this server does not fetch image URLs; send a \
             \"base64\" source",
        )),
        _ => Err(InvalidRequest::expected(
            "source.type",
            "\"base64\"",
            source.get("type").unwrap_or(&Value::Null),
        )),
    }
}

fn check_media_type(media_type: &str) -> Result<(), InvalidRequest> {
    match media_type {
        "image/png" | "image/jpeg" | "image/jpg" | "image/webp" | "image/gif" => Ok(()),
        _ => Err(InvalidRequest::new(format!(
            "image type {media_type:?} is not supported; send PNG, JPEG, WebP or GIF"
        ))),
    }
}

fn decode(data: &str) -> Result<Vec<u8>, InvalidRequest> {
    let data: String = data.chars().filter(|c| !c.is_ascii_whitespace()).collect();
    BASE64
        .decode(data)
        .map_err(|e| InvalidRequest::new(format!("the image's base64 does not decode: {e}")))
}

#[derive(Debug)]
pub(super) struct DecodedVideoFrame {
    pub(super) rgb: RgbImage,
    pub(super) hash: [u8; 32],
    pub(super) time_sec: f64,
}

#[cfg(not(all(feature = "ffmpeg", target_os = "linux")))]
struct TempVideoFile(PathBuf);

#[cfg(not(all(feature = "ffmpeg", target_os = "linux")))]
impl Drop for TempVideoFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

/// Maps a supported video MIME type to its file extension for `ffmpeg` container probing.
fn video_container_ext(media_type: &str) -> Option<&'static str> {
    match media_type {
        "video/mp4" | "video/m4v" => Some("mp4"),
        "video/webm" => Some("webm"),
        "video/quicktime" => Some("mov"),
        "video/x-matroska" | "video/mkv" => Some("mkv"),
        "video/avi" | "video/x-msvideo" => Some("avi"),
        "video/ogg" => Some("ogv"),
        "video/mpeg" => Some("mpg"),
        "video/3gpp" => Some("3gp"),
        _ => None,
    }
}

/// Extracts decoded RGB video frames and exact per-frame timestamps (seconds) from a `video`,
/// `video_url`, or `input_video` content part, uniformly subsampling to at most `max_frames`.
///
/// Accepts:
/// - `{"type": "video", "frames": ["data:image/...", ...], "fps": 2.0}`
/// - `{"type": "video", "video": ["data:image/...", ...], "fps": 2.0}`
/// - `{"type": "video_url", "video_url": {"url": "data:image/gif;base64,..."}}` (animated GIF)
/// - `{"type": "video_url", "video_url": {"url": "data:video/mp4;base64,..."}}` (MP4/WebM/MOV/MKV via `ffmpeg`)
/// - `{"type": "video", "source": {"type": "base64", "media_type": "video/mp4", "data": "..."}}`
#[expect(
    clippy::too_many_lines,
    reason = "handles frame arrays, animated GIFs, and ffmpeg video containers uniformly"
)]
fn decode_video_frames(
    part: &Value,
    max_frames: usize,
) -> Result<Vec<DecodedVideoFrame>, InvalidRequest> {
    let fps = part
        .get("fps")
        .or_else(|| part.get("video_url").and_then(|v| v.get("fps")))
        .and_then(Value::as_f64)
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(2.0);

    // 1. Frame list in `frames` or `video` (or `video_url.frames`).
    let frame_list = part
        .get("frames")
        .and_then(Value::as_array)
        .or_else(|| part.get("video").and_then(Value::as_array))
        .or_else(|| {
            part.get("video_url")
                .and_then(|v| v.get("frames"))
                .and_then(Value::as_array)
        });
    if let Some(list) = frame_list {
        let selected = uniform_sample_indices(list.len(), max_frames);
        let mut out = Vec::with_capacity(selected.len());
        for orig_idx in selected {
            let item = &list[orig_idx];
            let bytes = match item {
                Value::String(url) => data_url(url),
                Value::Object(_) => image_bytes(item),
                other => Err(InvalidRequest::expected(
                    "frames[]",
                    "a data:image/...;base64,... string or image object",
                    other,
                )),
            }
            .map_err(|e| e.within(format_args!("frames[{orig_idx}]")))?;
            let _ = image_size(&bytes).map_err(|e| e.within(format_args!("frames[{orig_idx}]")))?;
            let rgb = decode_rgb_plain(&bytes).map_err(|e| {
                InvalidRequest::new(format!("frames[{orig_idx}] could not be decoded: {e:#}"))
            })?;
            let hash = hash_bytes(&bytes);
            #[expect(clippy::cast_precision_loss, reason = "frame index fits in f64")]
            let time_sec = (orig_idx as f64 + 0.5) / fps;
            out.push(DecodedVideoFrame {
                rgb,
                hash,
                time_sec,
            });
        }
        return Ok(out);
    }

    // 2. Anthropic-style `source: {"type": "base64", "media_type": ..., "data": ...}`.
    if let Some(source) = part.get("source") {
        match source.get("type").and_then(Value::as_str) {
            Some("base64") => {
                let media_type = source
                    .get("media_type")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let data = source.get("data").and_then(Value::as_str).ok_or_else(|| {
                    InvalidRequest::missing("source.data", "the video's base64 string")
                })?;
                return decode_inline_video_media(media_type, data, fps, max_frames);
            }
            Some("url") => {
                return Err(InvalidRequest::field(
                    "source.type",
                    "\"url\" is not supported: this server does not fetch remote video URLs; \
                     send a \"base64\" source or extracted frames",
                ));
            }
            _ => {
                return Err(InvalidRequest::expected(
                    "source.type",
                    "\"base64\"",
                    source.get("type").unwrap_or(&Value::Null),
                ));
            }
        }
    }

    // 3. Inline `data:` URL in `video_url` / `video` / `url` (animated GIF or MP4/WebM/MOV/MKV).
    let url = ["video_url", "video", "url"]
        .iter()
        .find_map(|key| part.get(*key))
        .map(|v| match v {
            Value::Object(o) => o.get("url").unwrap_or(&Value::Null),
            other => other,
        })
        .and_then(Value::as_str);
    if let Some(url) = url {
        if let Some(rest) = url.strip_prefix("data:") {
            let (header, data) = rest
                .split_once(',')
                .ok_or_else(|| InvalidRequest::new("the video's data: URL has no comma"))?;
            let Some(media_type) = header.strip_suffix(";base64") else {
                return Err(InvalidRequest::new("the video's data: URL must be base64"));
            };
            return decode_inline_video_media(media_type, data, fps, max_frames);
        }
        return Err(InvalidRequest::new(format!(
            "this server does not fetch remote video URLs (got {}); send a \
             data:video/mp4;base64,... URL, an animated data:image/gif;base64,... URL, \
             or extracted frames as {{\"type\": \"video\", \"frames\": [...]}}",
            crate::serve::invalid::quote(url)
        )));
    }

    Err(InvalidRequest::missing(
        "frames",
        "an array of data:image/...;base64,... frames or a data:video/mp4;base64,... / \
         data:image/gif;base64,... URL",
    ))
}

/// Decodes an inline base64 animated GIF or video container (`mp4`/`webm`/`mov`/`mkv`/etc.).
fn decode_inline_video_media(
    media_type: &str,
    b64_data: &str,
    fps: f64,
    max_frames: usize,
) -> Result<Vec<DecodedVideoFrame>, InvalidRequest> {
    if media_type == "image/gif" {
        let bytes = decode(b64_data)?;
        let _ = image_size(&bytes)?;
        return decode_gif_frames(&bytes, max_frames);
    }
    if let Some(ext) = video_container_ext(media_type) {
        let bytes = decode(b64_data)?;
        if bytes.is_empty() {
            return Err(InvalidRequest::new("the video payload is empty"));
        }
        if bytes.len() > MAX_VIDEO_CONTAINER_BYTES {
            return Err(InvalidRequest::new(format!(
                "the video container is {} bytes, exceeding the {} byte limit",
                bytes.len(),
                MAX_VIDEO_CONTAINER_BYTES
            )));
        }
        #[cfg(all(feature = "ffmpeg", target_os = "linux"))]
        {
            let _ = ext;
            return crate::serve::ffmpeg_decode::decode_container(&bytes, fps, max_frames);
        }
        #[cfg(not(all(feature = "ffmpeg", target_os = "linux")))]
        {
            return decode_container_via_ffmpeg(&bytes, ext, fps, max_frames);
        }
    }
    Err(InvalidRequest::new(format!(
        "video media type {media_type:?} is not supported; send video/mp4, video/webm, \
         video/quicktime, video/x-matroska, image/gif, or extracted image frames"
    )))
}

/// Decodes an animated GIF directly to RGB frames with exact per-frame cumulative timestamps
/// (zero intermediate PNG re-encoding) and uniform subsampling when frames exceed `max_frames`.
fn decode_gif_frames(
    bytes: &[u8],
    max_frames: usize,
) -> Result<Vec<DecodedVideoFrame>, InvalidRequest> {
    let decoder = GifDecoder::new(Cursor::new(bytes))
        .map_err(|e| InvalidRequest::new(format!("GIF could not be decoded: {e}")))?;
    let frames_raw = decoder
        .into_frames()
        .collect_frames()
        .map_err(|e| InvalidRequest::new(format!("GIF frames could not be read: {e}")))?;
    if frames_raw.is_empty() {
        return Err(InvalidRequest::new("GIF contains no frames"));
    }
    let mut cum_ms = 0.0f64;
    let mut mid_times = Vec::with_capacity(frames_raw.len());
    for frame in &frames_raw {
        let (num, den) = frame.delay().numer_denom_ms();
        let ms = if den > 0 && num > 0 {
            f64::from(num) / f64::from(den)
        } else {
            100.0
        };
        mid_times.push((cum_ms + 0.5 * ms) / 1000.0);
        cum_ms += ms;
    }
    let selected = uniform_sample_indices(frames_raw.len(), max_frames);
    let mut out = Vec::with_capacity(selected.len());
    for idx in selected {
        let rgba = frames_raw[idx].buffer();
        let rgb = rgba_to_rgb_white(rgba);
        let hash = hash_bytes(rgb.as_raw());
        out.push(DecodedVideoFrame {
            rgb,
            hash,
            time_sec: mid_times[idx],
        });
    }
    Ok(out)
}

/// Extracts up to `max_frames` RGB frames from a video container using `ffmpeg` (+ `ffprobe`
/// for automatic uniform FPS downsampling across long clips).
#[cfg(not(all(feature = "ffmpeg", target_os = "linux")))]
fn decode_container_via_ffmpeg(
    bytes: &[u8],
    ext: &str,
    requested_fps: f64,
    max_frames: usize,
) -> Result<Vec<DecodedVideoFrame>, InvalidRequest> {
    static NEXT_TMP: AtomicU64 = AtomicU64::new(0);
    let id = NEXT_TMP.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!("siphon-vid-{}-{id}.{ext}", std::process::id()));
    fs::write(&path, bytes).map_err(|e| {
        InvalidRequest::new(format!("failed to stage video container for decoding: {e}"))
    })?;
    let _guard = TempVideoFile(path.clone());

    let duration_sec = probe_video_duration(&path);
    #[expect(clippy::cast_precision_loss, reason = "max_frames is small")]
    let eff_fps = match duration_sec {
        Some(dur) if dur > 0.0 && dur * requested_fps > max_frames as f64 => {
            (max_frames as f64 / dur).max(0.05)
        }
        _ => requested_fps,
    };

    let vf = format!(
        "fps={eff_fps:.6},scale=min(1280\\,iw):min(1280\\,ih):force_original_aspect_ratio=decrease"
    );
    let output = Command::new("ffmpeg")
        .args([
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
        ])
        .arg(&path)
        .args([
            "-an",
            "-sn",
            "-dn",
            "-vf",
            &vf,
            "-frames:v",
            &max_frames.to_string(),
            "-f",
            "image2pipe",
            "-vcodec",
            "ppm",
            "-",
        ])
        .output()
        .map_err(|e| {
            if e.kind() == ErrorKind::NotFound {
                InvalidRequest::new(
                    "video container decoding requires `ffmpeg` on PATH; install ffmpeg or send \
                     extracted frames as {\"type\": \"video\", \"frames\": [...]} or an animated GIF",
                )
            } else {
                InvalidRequest::new(format!("failed to launch ffmpeg: {e}"))
            }
        })?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let detail = stderr.trim();
        return Err(InvalidRequest::new(if detail.is_empty() {
            "ffmpeg failed to decode the video container".to_owned()
        } else {
            format!("ffmpeg failed to decode the video container: {detail}")
        }));
    }
    let frames = parse_ppm_stream(&output.stdout)
        .map_err(|e| InvalidRequest::new(format!("failed to parse decoded video frames: {e:#}")))?;
    if frames.is_empty() {
        return Err(InvalidRequest::new(
            "the video container yielded no decodable video frames",
        ));
    }
    let mut out = Vec::with_capacity(frames.len());
    for (idx, rgb) in frames.into_iter().enumerate() {
        let hash = hash_bytes(rgb.as_raw());
        #[expect(clippy::cast_precision_loss, reason = "frame index is small")]
        let time_sec = (idx as f64 + 0.5) / eff_fps;
        out.push(DecodedVideoFrame {
            rgb,
            hash,
            time_sec,
        });
    }
    Ok(out)
}

/// Probes container duration in seconds via `ffprobe`, returning `None` if unavailable.
#[cfg(not(all(feature = "ffmpeg", target_os = "linux")))]
fn probe_video_duration(path: &std::path::Path) -> Option<f64> {
    let output = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
        ])
        .arg(path)
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let text = std::str::from_utf8(&output.stdout).ok()?.trim();
    text.parse::<f64>()
        .ok()
        .filter(|d| d.is_finite() && *d > 0.0)
}

/// Parses a concatenated stream of binary PPM (`P6`) frames emitted by `ffmpeg -f image2pipe -vcodec ppm`.
#[cfg(any(not(all(feature = "ffmpeg", target_os = "linux")), test))]
fn parse_ppm_stream(data: &[u8]) -> anyhow::Result<Vec<RgbImage>> {
    fn next_token<'a>(data: &'a [u8], pos: &mut usize) -> Option<&'a [u8]> {
        while *pos < data.len() {
            let b = data[*pos];
            if b.is_ascii_whitespace() {
                *pos += 1;
            } else if b == b'#' {
                while *pos < data.len() && data[*pos] != b'\n' {
                    *pos += 1;
                }
            } else {
                break;
            }
        }
        if *pos >= data.len() {
            return None;
        }
        let start = *pos;
        while *pos < data.len() && !data[*pos].is_ascii_whitespace() && data[*pos] != b'#' {
            *pos += 1;
        }
        Some(&data[start..*pos])
    }

    let mut pos = 0usize;
    let mut frames = Vec::new();
    while let Some(magic) = next_token(data, &mut pos) {
        anyhow::ensure!(magic == b"P6", "expected PPM P6 magic, got {magic:?}");
        let width: u32 = std::str::from_utf8(
            next_token(data, &mut pos).ok_or_else(|| anyhow::anyhow!("truncated PPM width"))?,
        )?
        .parse()?;
        let height: u32 = std::str::from_utf8(
            next_token(data, &mut pos).ok_or_else(|| anyhow::anyhow!("truncated PPM height"))?,
        )?
        .parse()?;
        let maxval: u32 = std::str::from_utf8(
            next_token(data, &mut pos).ok_or_else(|| anyhow::anyhow!("truncated PPM maxval"))?,
        )?
        .parse()?;
        anyhow::ensure!(maxval == 255, "unsupported PPM maxval {maxval}");
        anyhow::ensure!(
            width > 0 && height > 0 && (width as usize) * (height as usize) <= MAX_DECODE_PIXELS,
            "invalid PPM frame dimensions {width}x{height}"
        );
        // PPM specifies a single whitespace byte between `maxval` and the binary RGB raster.
        anyhow::ensure!(
            pos < data.len() && data[pos].is_ascii_whitespace(),
            "missing whitespace after PPM header"
        );
        pos += 1;
        let byte_len = (width as usize) * (height as usize) * 3;
        anyhow::ensure!(
            pos + byte_len <= data.len(),
            "truncated PPM pixel raster ({} < {})",
            data.len().saturating_sub(pos),
            byte_len
        );
        let pixels = data[pos..pos + byte_len].to_vec();
        pos += byte_len;
        let img = RgbImage::from_raw(width, height, pixels)
            .ok_or_else(|| anyhow::anyhow!("failed to build RgbImage from PPM raster"))?;
        frames.push(img);
    }
    Ok(frames)
}

#[cfg(test)]
pub(crate) mod tests {
    use serde_json::json;

    use super::*;

    /// A 1x1 PNG.
    pub(crate) const PNG_1X1: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk\
                                      +M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==";

    /// A PNG of `width` x `height` with no pixel data: enough for the size check.
    pub(crate) fn png_header(width: u32, height: u32) -> String {
        let chunk = |kind: &[u8], data: &[u8]| {
            let body: Vec<u8> = kind.iter().chain(data).copied().collect();
            let crc = !body.iter().fold(!0u32, |mut c, &b| {
                c ^= u32::from(b);
                for _ in 0..8 {
                    c = (c >> 1) ^ (0xedb8_8320 & (c & 1).wrapping_neg());
                }
                c
            });
            let mut out = (data.len() as u32).to_be_bytes().to_vec();
            out.extend(body);
            out.extend(crc.to_be_bytes());
            out
        };
        let mut header = width.to_be_bytes().to_vec();
        header.extend(height.to_be_bytes());
        header.extend([8, 6, 0, 0, 0]);
        let mut bytes = b"\x89PNG\r\n\x1a\n".to_vec();
        bytes.extend(chunk(b"IHDR", &header));
        bytes.extend(chunk(b"IDAT", &[]));
        bytes.extend(chunk(b"IEND", &[]));
        BASE64.encode(bytes)
    }

    /// Preprocessing that reads only the header: a grid of 20-pixel patches, padded to whole
    /// 40-pixel tokens, and a hash of the bytes. It shrinks nothing.
    pub(crate) struct Fake;

    /// Stand-in marker ids around the placeholders.
    pub(crate) const START: u32 = 200_005;
    pub(crate) const PLACEHOLDER: u32 = 200_054;
    pub(crate) const END: u32 = 200_010;

    impl Preprocess for Fake {
        fn prepare(&self, bytes: &[u8]) -> anyhow::Result<PreparedImage> {
            let (width, height) = ImageReader::new(Cursor::new(bytes))
                .with_guessed_format()?
                .into_dimensions()?;
            let mut hash = [0u8; 32];
            for (i, b) in bytes.iter().enumerate() {
                hash[i % 32] = hash[i % 32].wrapping_mul(31).wrapping_add(*b);
            }
            let patches = |side: u32| 2 * side.div_ceil(40) as usize;
            Ok(PreparedImage {
                grid: [1, patches(height), patches(width)],
                patches: Vec::new(),
                hash,
            })
        }

        fn prompt_tokens(&self, image: &PreparedImage) -> Vec<u32> {
            let mut ids = vec![START];
            ids.extend(std::iter::repeat_n(PLACEHOLDER, image.tokens()));
            ids.push(END);
            ids
        }
    }

    /// Images shrink to 1,600 x 1,600 pixels at most, so up to 41 x 41 tokens.
    pub(crate) fn vision(max_images: usize) -> Vision {
        Vision::new(Box::new(Fake), 40, PLACEHOLDER, 1600 * 1600, max_images)
    }

    pub(crate) fn image_url(width: u32, height: u32) -> Value {
        json!({"type": "image_url", "image_url": {"url": format!(
            "data:image/png;base64,{}", png_header(width, height))}})
    }

    #[test]
    fn image_parts_decode_data_urls_and_base64_sources() {
        let png = BASE64.decode(PNG_1X1).unwrap();
        let url = format!("data:image/png;base64,{PNG_1X1}");
        for part in [
            json!({"type": "image_url", "image_url": {"url": url, "detail": "high"}}),
            json!({"type": "image_url", "image_url": url}),
            json!({"type": "input_image", "image_url": url}),
            json!({"type": "image", "image": url}),
            json!({"type": "image", "source": {"type": "base64", "media_type": "image/png",
                   "data": PNG_1X1}}),
        ] {
            assert_eq!(image_bytes(&part).unwrap(), png, "{part}");
        }
        // Unpadded and wrapped base64 decodes too.
        let wrapped = format!("data:image/png;base64,{}\n", PNG_1X1.trim_end_matches('='));
        assert_eq!(
            image_bytes(&json!({"type": "image_url", "image_url": wrapped})).unwrap(),
            png
        );
    }

    #[test]
    fn image_parts_refuse_urls_and_other_types() {
        let refused = |part: Value| image_bytes(&part).unwrap_err().to_string();
        assert!(
            refused(json!({"type": "image_url", "image_url": {"url": "https://x/y.png"}}))
                .starts_with("this server does not fetch image URLs")
        );
        assert_eq!(
            refused(json!({"type": "image", "source": {"type": "url", "url": "https://x"}})),
            "source.type: \"url\" is not supported: this server does not fetch image URLs; \
             send a \"base64\" source"
        );
        assert!(
            refused(json!({"type": "image_url", "image_url": "data:image/tiff;base64,AAAA"}))
                .contains("not supported")
        );
        assert!(
            refused(json!({"type": "image_url", "image_url": "data:image/png,rawbytes"}))
                .contains("must be base64")
        );
        assert!(
            refused(json!({"type": "image_url", "image_url": "data:image/png;base64,***"}))
                .contains("does not decode")
        );
        assert_eq!(
            refused(json!({"type": "image_url"})),
            "image_url.url: missing; expected a data:image/...;base64,... URL string"
        );
    }

    #[test]
    fn limits_count_tokens_decoded_pixels_and_images() {
        let v = vision(2);
        assert_eq!(v.max_image_tokens(), 41 * 41);
        // 400 x 400 pixels is 100 tokens, and 401 pads to 11 x 10.
        let (image, ids, first) = v.image(&image_url(400, 400)).unwrap();
        assert_eq!((image.tokens(), ids.len(), first), (100, 102, 1));
        assert_eq!(v.image(&image_url(401, 400)).unwrap().0.tokens(), 110);
        // Fake shrinks nothing: 1,641 x 1,641 pixels pads to 42 x 42 tokens, past the
        // limit, as an image too narrow to shrink into it would.
        let refused = v.image(&image_url(1641, 1641)).unwrap_err().to_string();
        assert!(refused.contains("1764 image tokens"), "{refused}");
        let refused = v.image(&image_url(10_000, 5001)).unwrap_err().to_string();
        assert!(refused.contains("decodes at most"), "{refused}");
        let not_an_image = json!({"type": "image_url", "image_url": "data:image/png;base64,AAAA"});
        assert!(
            v.image(&not_an_image)
                .unwrap_err()
                .to_string()
                .contains("not PNG")
        );

        let mut collector = Collector::new(Some(&v));
        assert_eq!(collector.image(&image_url(40, 80), 10).unwrap().len(), 4);
        collector.image(&image_url(40, 40), 20).unwrap();
        let third = collector
            .image(&image_url(40, 40), 30)
            .unwrap_err()
            .to_string();
        assert!(third.contains("--max-images"), "{third}");
        let offsets: Vec<usize> = collector.images.iter().map(|i| i.offset).collect();
        assert_eq!(offsets, [11, 21]);
        // Without --vision, today's refusal.
        let off = Collector::new(None)
            .image(&image_url(40, 40), 0)
            .unwrap_err()
            .to_string();
        assert_eq!(
            off,
            "image input is off on this server; start it with --vision to accept images"
        );
    }

    /// The checkpoint's preprocessing config, at its default pixel limit.
    fn checkpoint_config() -> VisionConfig {
        let dir = std::env::var_os("SIPHON_MODEL").expect("set SIPHON_MODEL");
        VisionConfig::load(std::path::Path::new(&dir)).unwrap()
    }

    /// siphon-serve's prompt for each reference fixture's image and question equals the one
    /// `reference/vision_capture.py` built: the same ids, so the same token count.
    #[test]
    #[ignore = "needs the tokenizer (SIPHON_MODEL)"]
    fn renders_the_reference_fixture_prompts() {
        let mut vocab = crate::serve::chat::tests::vocab();
        let config = checkpoint_config();
        let (start, placeholder, end) = (
            config.content_image_id,
            config.image_token_id,
            config.end_message_id,
        );
        let side = config.token_size();
        let max_pixels = vision::DEFAULT_MAX_PIXELS;
        vocab.set_vision(Some(Vision::new(
            Box::new(config),
            side,
            placeholder,
            max_pixels,
            4,
        )));
        let s = vocab.special;
        assert_eq!(end, s.end_message);
        let fixtures = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../reference/fixtures/vision");
        for name in ["tiny", "alpha", "tall", "square", "screenshot", "huge"] {
            let meta: Value = serde_json::from_str(
                &std::fs::read_to_string(fixtures.join(format!("{name}.json"))).unwrap(),
            )
            .unwrap();
            let file = meta["file"].as_str().unwrap();
            let media_type = match file.rsplit('.').next() {
                Some("png") => "image/png",
                Some("gif") => "image/gif",
                Some("webp") => "image/webp",
                _ => "image/jpeg",
            };
            let data = BASE64.encode(std::fs::read(fixtures.join(file)).unwrap());
            let question = meta["text"]["prompt"].as_str().unwrap();
            let messages = json!([{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": format!(
                    "data:{media_type};base64,{data}")}},
                {"type": "text", "text": question},
            ]}]);
            let rendered = vocab
                .render_prompt(
                    messages.as_array().unwrap(),
                    &[],
                    0.0,
                    &crate::serve::chat::Ending::Generate,
                )
                .unwrap();
            let tokens = usize::try_from(meta["tokens"].as_u64().unwrap()).unwrap();
            let mut want = vec![s.message_system, s.content_text];
            want.extend(vocab.encode("Thinking effort level: 0"));
            want.extend([s.end_message, s.message_user, start]);
            want.extend(std::iter::repeat_n(placeholder, tokens));
            want.extend([s.end_message, s.message_user, s.content_text]);
            want.extend(vocab.encode(question));
            want.extend([s.end_message, s.message_model]);
            assert_eq!(rendered.ids, want, "{name}");
            assert_eq!(
                rendered.ids.len() as u64,
                meta["text"]["prompt_tokens"].as_u64().unwrap(),
                "{name}"
            );
            let image = &rendered.images[0];
            assert_eq!(image.image.tokens(), tokens, "{name}");
            assert_eq!(rendered.ids[image.positions()].len(), tokens);
            assert!(
                rendered.ids[image.positions()]
                    .iter()
                    .all(|&id| id == placeholder)
            );
        }
    }

    #[test]
    #[ignore = "needs the tokenizer (SIPHON_MODEL)"]
    fn chat_images_take_their_place_in_the_template() {
        let mut vocab = crate::serve::chat::tests::vocab();
        let messages = json!([
            {"role": "user", "content": [
                {"type": "text", "text": "Compare"},
                image_url(40, 40),
                {"type": "text", "text": "with"},
                image_url(80, 80),
            ]},
        ]);
        let messages = messages.as_array().unwrap();
        let generate = &crate::serve::chat::Ending::Generate;
        // Without --vision, today's refusal.
        let off = vocab
            .render_prompt(messages, &[], 0.0, generate)
            .unwrap_err()
            .to_string();
        assert_eq!(
            off,
            "messages[0].content[1]: image input is off on this server; start it with --vision \
             to accept images"
        );

        vocab.set_vision(Some(vision(4)));
        let rendered = vocab.render_prompt(messages, &[], 0.0, generate).unwrap();
        let text = vocab.decode(&rendered.ids);
        assert!(
            text.ends_with(
                "<|message_user|><|content_text|>Compare<|end_message|>\
                 <|message_user|><|content_image|><|unused_200054|><|end_message|>\
                 <|message_user|><|content_text|>with<|end_message|>\
                 <|message_user|><|content_image|><|unused_200054|><|unused_200054|>\
                 <|unused_200054|><|unused_200054|><|end_message|><|message_model|>"
            ),
            "{text}"
        );
        let runs: Vec<(usize, usize)> = rendered
            .images
            .iter()
            .map(|i| (i.offset, i.image.tokens()))
            .collect();
        let first = rendered
            .ids
            .iter()
            .position(|&id| id == PLACEHOLDER)
            .unwrap();
        // The second run starts after the first's end marker, the text block of "with" and
        // its own header and start marker.
        assert_eq!(runs, [(first, 1), (first + 8, 4)]);
        // The tokenizer route counts the same prompt.
        assert_eq!(
            vocab.render_to(messages, &[], 0.0, generate).unwrap(),
            rendered.ids
        );
        // Images belong to user and tool messages only.
        let assistant = json!([{"role": "user", "content": "Hi"},
                               {"role": "assistant", "content": [image_url(40, 40)]}]);
        let refused = vocab
            .render_prompt(assistant.as_array().unwrap(), &[], 0.0, generate)
            .unwrap_err()
            .to_string();
        assert!(refused.contains("user and tool messages"), "{refused}");
    }

    #[test]
    fn keys_replace_placeholders_by_the_image_hash() {
        let v = vision(4);
        let image = |offset, seed: u8| PromptImage {
            offset,
            image: PreparedImage {
                grid: [1, 4, 10],
                patches: Vec::new(),
                hash: std::array::from_fn(|i| seed.wrapping_add(i as u8)),
            },
        };
        let prompt: Vec<u32> = (0..30).collect();
        assert_eq!(v.cache_key(&prompt, &[]), None);
        let a = v.cache_key(&prompt, &[image(5, 1)]).unwrap();
        let b = v.cache_key(&prompt, &[image(5, 2)]).unwrap();
        assert_eq!(a.len(), prompt.len());
        assert_eq!(a[..5], prompt[..5]);
        assert_eq!(a[15..], prompt[15..]);
        assert!(a[5..15].iter().all(|&id| id >= KEY_BASE));
        assert!(a[5..15].iter().zip(&b[5..15]).all(|(x, y)| x != y));
        assert_eq!(a, v.cache_key(&prompt, &[image(5, 1)]).unwrap());
        // The same image under another pixel limit keys differently.
        let smaller = Vision::new(Box::new(Fake), 40, PLACEHOLDER, 800 * 800, 4);
        let c = smaller.cache_key(&prompt, &[image(5, 1)]).unwrap();
        assert!(a[5..15].iter().zip(&c[5..15]).all(|(x, y)| x != y));
    }

    #[test]
    fn qwen4_video_frame_list_and_gif_collect_with_timestamps() {
        use image::codecs::gif::{GifEncoder, Repeat};
        use image::{Delay, Frame, Rgba, RgbaImage};
        use siphon::vision::Qwen4VisionProcessor;

        let proc = Qwen4VisionProcessor {
            patch_size: 16,
            temporal_patch_size: 2,
            merge_size: 2,
            min_pixels: 4096,
            max_pixels: 262_144,
            video_min_pixels: 4096,
            video_max_pixels: 25_165_824,
            mean: [0.5, 0.5, 0.5],
            std: [0.5, 0.5, 0.5],
            vision_start_id: 248_053,
            vision_end_id: 248_054,
            image_token_id: 248_056,
            video_token_id: 248_057,
        };
        let v = Vision::new(Box::new(proc), 32, 248_056, 262_144, 16);

        // 1. Frame-list video with 4 PNG frames -> 2 temporal pairs with timestamps.
        let mut png_bytes = Vec::new();
        image::RgbImage::from_pixel(64, 64, image::Rgb([10, 20, 30]))
            .write_to(&mut Cursor::new(&mut png_bytes), ImageFormat::Png)
            .unwrap();
        let f_url = format!(
            "data:image/png;base64,{}",
            base64::engine::general_purpose::STANDARD.encode(&png_bytes)
        );
        let part = json!({
            "type": "video",
            "video": [f_url, f_url, f_url, f_url],
            "fps": 2.0
        });
        let mut collector = Collector::new(Some(&v));
        let encoded_texts = std::cell::RefCell::new(Vec::new());
        let ids = collector
            .video(&part, 10, &|t, out| {
                encoded_texts.borrow_mut().push(t.to_owned());
                out.push(999);
            })
            .unwrap();
        assert_eq!(collector.images.len(), 2);
        assert_eq!(
            *encoded_texts.borrow(),
            vec!["<0.5 seconds>", "<1.5 seconds>"]
        );
        // Each frame expands to: 1 timestamp token + <|vision_start|> + 4 video_pad + <|vision_end|>.
        assert_eq!(ids.len(), 2 * (1 + 6));
        assert_eq!(collector.images[0].offset, 10 + 2);
        assert_eq!(collector.images[1].offset, 10 + 7 + 2);
        assert!(
            ids[2..6].iter().all(|&id| id == 248_057) && ids[9..13].iter().all(|&id| id == 248_057)
        );

        // 2. Animated GIF video_url with 2 frames (500ms delay each).
        let mut gif_bytes = Vec::new();
        {
            let mut enc = GifEncoder::new(&mut gif_bytes);
            enc.set_repeat(Repeat::Infinite).unwrap();
            let red = RgbaImage::from_pixel(64, 64, Rgba([255, 0, 0, 255]));
            let blue = RgbaImage::from_pixel(64, 64, Rgba([0, 0, 255, 255]));
            enc.encode_frame(Frame::from_parts(
                red,
                0,
                0,
                Delay::from_numer_denom_ms(500, 1),
            ))
            .unwrap();
            enc.encode_frame(Frame::from_parts(
                blue,
                0,
                0,
                Delay::from_numer_denom_ms(500, 1),
            ))
            .unwrap();
        }
        let gif_part = json!({
            "type": "video_url",
            "video_url": {
                "url": format!(
                    "data:image/gif;base64,{}",
                    base64::engine::general_purpose::STANDARD.encode(&gif_bytes)
                )
            }
        });
        let mut gif_collector = Collector::new(Some(&v));
        let gif_ts = std::cell::RefCell::new(Vec::new());
        let gif_ids = gif_collector
            .video(&gif_part, 0, &|t, out| {
                gif_ts.borrow_mut().push(t.to_owned());
                out.push(999);
            })
            .unwrap();
        assert_eq!(gif_collector.images.len(), 1);
        assert_eq!(*gif_ts.borrow(), vec!["<0.5 seconds>"]);
        assert_eq!(gif_ids.len(), 7);
    }

    #[test]
    fn video_uniform_subsampling_and_variable_gif() {
        use image::codecs::gif::{GifEncoder, Repeat};
        use image::{Delay, Frame, Rgba, RgbaImage};
        use siphon::vision::Qwen4VisionProcessor;

        let proc = Qwen4VisionProcessor {
            patch_size: 16,
            temporal_patch_size: 2,
            merge_size: 2,
            min_pixels: 4096,
            max_pixels: 262_144,
            video_min_pixels: 4096,
            video_max_pixels: 25_165_824,
            mean: [0.5, 0.5, 0.5],
            std: [0.5, 0.5, 0.5],
            vision_start_id: 248_053,
            vision_end_id: 248_054,
            image_token_id: 248_056,
            video_token_id: 248_057,
        };
        // Cap to 4 video frames: a 10-frame video at 2 fps (5s) is uniformly subsampled across
        // the full timeline instead of rejected.
        let v = Vision::new(Box::new(proc), 32, 248_056, 262_144, 2).with_video_limits(4, 262_144);
        assert!(v.body_bytes() >= VIDEO_BODY_BYTES);

        let mut png_bytes = Vec::new();
        image::RgbImage::from_pixel(64, 64, image::Rgb([40, 80, 120]))
            .write_to(&mut Cursor::new(&mut png_bytes), ImageFormat::Png)
            .unwrap();
        let f_url = format!(
            "data:image/png;base64,{}",
            base64::engine::general_purpose::STANDARD.encode(&png_bytes)
        );
        let frames: Vec<Value> = (0..10).map(|_| json!(f_url)).collect();
        let part = json!({"type": "video", "frames": frames, "fps": 2.0});
        let mut collector = Collector::new(Some(&v));
        let ts = std::cell::RefCell::new(Vec::new());
        let _ids = collector
            .video(&part, 0, &|t, out| {
                ts.borrow_mut().push(t.to_owned());
                out.push(999);
            })
            .unwrap();
        // 4 sampled frames -> 2 temporal pairs covering start and end of the 5-second clip.
        assert_eq!(collector.images.len(), 2);
        let ts = ts.into_inner();
        assert_eq!(ts.len(), 2);
        assert_eq!(ts[0], "<1.0 seconds>");
        assert_eq!(ts[1], "<4.0 seconds>");

        // Variable-delay GIF (100ms, 100ms, 900ms, 900ms):
        // frame midpoints = 0.05s, 0.15s, 0.65s, 1.55s -> pair midpoints = 0.1s, 1.1s.
        let mut gif_bytes = Vec::new();
        {
            let mut enc = GifEncoder::new(&mut gif_bytes);
            enc.set_repeat(Repeat::Infinite).unwrap();
            for (delay_ms, color) in [
                (100u32, [255, 0, 0, 255]),
                (100, [0, 255, 0, 255]),
                (900, [0, 0, 255, 255]),
                (900, [255, 255, 0, 255]),
            ] {
                enc.encode_frame(Frame::from_parts(
                    RgbaImage::from_pixel(64, 64, Rgba(color)),
                    0,
                    0,
                    Delay::from_numer_denom_ms(delay_ms, 1),
                ))
                .unwrap();
            }
        }
        let gif_part = json!({
            "type": "video",
            "source": {
                "type": "base64",
                "media_type": "image/gif",
                "data": base64::engine::general_purpose::STANDARD.encode(&gif_bytes),
            }
        });
        let mut gif_col = Collector::new(Some(&v));
        let gif_ts = std::cell::RefCell::new(Vec::new());
        let _ = gif_col
            .video(&gif_part, 0, &|t, out| {
                gif_ts.borrow_mut().push(t.to_owned());
                out.push(999);
            })
            .unwrap();
        assert_eq!(*gif_ts.borrow(), vec!["<0.1 seconds>", "<1.1 seconds>"]);
    }

    #[test]
    fn ppm_parser_and_ffmpeg_mp4_decode() {
        use siphon::vision::Qwen4VisionProcessor;

        // PPM stream parser handles concatenated binary P6 frames with comments.
        let mut stream = Vec::new();
        stream.extend_from_slice(b"P6\n# frame 0\n2 1\n255\n");
        stream.extend_from_slice(&[1, 2, 3, 4, 5, 6]);
        stream.extend_from_slice(b"P6 1 2 255 ");
        stream.extend_from_slice(&[10, 20, 30, 40, 50, 60]);
        let parsed = parse_ppm_stream(&stream).unwrap();
        assert_eq!(parsed.len(), 2);
        assert_eq!(parsed[0].dimensions(), (2, 1));
        assert_eq!(parsed[0].get_pixel(1, 0).0, [4, 5, 6]);
        assert_eq!(parsed[1].dimensions(), (1, 2));
        assert_eq!(parsed[1].get_pixel(0, 1).0, [40, 50, 60]);
        assert!(parse_ppm_stream(b"P3\n1 1\n255\n").is_err());

        // End-to-end MP4 container decode via ffmpeg (runs whenever ffmpeg is on PATH).
        let proc = Qwen4VisionProcessor {
            patch_size: 16,
            temporal_patch_size: 2,
            merge_size: 2,
            min_pixels: 4096,
            max_pixels: 262_144,
            video_min_pixels: 4096,
            video_max_pixels: 25_165_824,
            mean: [0.5, 0.5, 0.5],
            std: [0.5, 0.5, 0.5],
            vision_start_id: 248_053,
            vision_end_id: 248_054,
            image_token_id: 248_056,
            video_token_id: 248_057,
        };
        let v = Vision::new(Box::new(proc), 32, 248_056, 262_144, 2).with_video_limits(4, 262_144);
        let mp4_path = std::env::temp_dir().join(format!("siphon-test-{}.mp4", std::process::id()));
        let made = std::process::Command::new("ffmpeg")
            .args([
                "-y",
                "-nostdin",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc=duration=1.5:size=64x64:rate=4",
                "-pix_fmt",
                "yuv420p",
            ])
            .arg(&mp4_path)
            .status();
        if let Ok(status) = made
            && status.success()
        {
            let mp4_bytes = std::fs::read(&mp4_path).unwrap();
            let _ = std::fs::remove_file(&mp4_path);
            let mp4_part = json!({
                "type": "video_url",
                "video_url": {
                    "url": format!(
                        "data:video/mp4;base64,{}",
                        base64::engine::general_purpose::STANDARD.encode(&mp4_bytes)
                    )
                },
                "fps": 2.0
            });
            let mut mp4_col = Collector::new(Some(&v));
            let mp4_ts = std::cell::RefCell::new(Vec::new());
            let _ = mp4_col
                .video(&mp4_part, 0, &|t, out| {
                    mp4_ts.borrow_mut().push(t.to_owned());
                    out.push(999);
                })
                .unwrap();
            assert!(!mp4_col.images.is_empty());
            assert_eq!(mp4_col.images.len(), mp4_ts.borrow().len());
        } else {
            let _ = std::fs::remove_file(&mp4_path);
        }
    }

    #[test]
    fn muse_glimmer_vision_processor_prepares_and_emits_patch_tokens() {
        let cfg_json = r#"{
            "model_type": "muse_glimmer",
            "image_token_id": 200092,
            "video_token_id": 200091,
            "out_hidden_size": 6144,
            "projector_hidden_size": 4096,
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
                "pos_emb_width": 32
            }
        }"#;
        let cfg = MuseGlimmerVisionConfig::from_json_str(cfg_json, None, None)
            .expect("mg vision config")
            .with_max_pixels(1_000_000);
        let proc = VisionProcessor::MuseGlimmer(cfg);
        assert_eq!(proc.token_pixels(), 28);
        assert_eq!(proc.placeholder_token_id(), 200_092);

        let v = Vision::new(Box::new(proc), 28, 200_092, 1_000_000, DEFAULT_MAX_IMAGES);
        // 56x28 PNG -> 2x4 raw patches -> 2 merged <|patch|> tokens.
        let img = RgbImage::from_pixel(56, 28, image::Rgb([12, 34, 56]));
        let mut png = Cursor::new(Vec::new());
        img.write_to(&mut png, ImageFormat::Png).unwrap();
        let part = json!({
            "type": "image_url",
            "image_url": {
                "url": format!(
                    "data:image/png;base64,{}",
                    base64::engine::general_purpose::STANDARD.encode(png.into_inner())
                )
            }
        });
        let (prepared, ids, first) = v.image(&part).expect("prepare muse_glimmer image");
        assert_eq!(prepared.grid, [1, 2, 4]);
        assert_eq!(prepared.tokens(), 2);
        assert_eq!(prepared.patches.len(), 8 * 1176);
        assert_eq!(ids, vec![200_080, 200_092, 200_092, 200_081]);
        assert_eq!(first, 1);
    }
}
