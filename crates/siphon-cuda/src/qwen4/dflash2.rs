//! External DFlash 2 speculative drafter (`RadixArk/Qwen4-35B-A3B-Dflash2`) for Qwen 4 MoE.
//!
//! Architecture summary (`DFlash2DraftModel`):
//! - 5 sliding-window transformer layers (`hidden = 2048`, `inter = 6144`, `16Q / 2KV`,
//!   `head_dim = 128`, `sliding_window = 2048`, `ring_slots = 2056`, `rope_theta = 1e7`,
//!   standard RMSNorm with `eps = 1e-6`, NO Gemma `+1` offset).
//! - Each attention & MLP sublayer is wrapped in a 2-tap grouped dynamic convolution
//!   (`conv_group = 16`, `128` groups, `512` dynamic coefficients per row).
//! - Context fusion takes 5 unweighted mean-pooled target hyper-connection taps
//!   (`target_layer_ids = [19, 23, 27, 31, 35]`) through `fc [2048, 10240]` and `hidden_norm`,
//!   then projects each layer's K/V into fixed 2056-slot sliding KV rings (~10.5 MiB total).
//! - Block input is 8 rows: row 0 = raw `embed[anchor]` (no embed norm), rows `1..8` = raw
//!   `embed[mask_token_id]`.
//! - Candidate selector keeps `predecessor_codebook` and `successor_codebook` (`[248320, 256]`)
//!   in pinned, device-mapped host RAM ([`HostMapped`], 0 VRAM) and reuses `draft_topk_*` +
//!   `draft_select` (with `softcap = 0.0`) for both greedy and coupled Gumbel-max sampling.

use std::{path::Path, sync::Arc};

use anyhow::{Context as _, ensure};
use cudarc::driver::{CudaSlice, CudaStream, CudaView};
use half::bf16;
use safetensors::Dtype;
use serde_json::Value;
use siphon::{Checkpoint, Qwen4Config};

use crate::{
    DeviceIn, DeviceOut, Gpu,
    draft::rope_inv_freq_theta,
    gpu::{GraphCache, HostMapped, capture_graph},
    ops::{
        draft::{
            CONTROL, DEFAULT_DRAFT_TEMP_SCALE, DraftKernels, RACE_WORDS, TOP_K, TopkScratch,
            race_words_sampling,
        },
        qwen4::Qwen4Ops,
        sample::Sampling,
    },
    qwen4::{
        model::{Bf16Proj, DenseLinear, MAX_QWEN4_VERIFY},
        weights::Qwen4Fp8Matrix,
    },
};

/// Block size of Qwen 4 DFlash 2 (1 anchor row + 7 mask rows).
pub const DFLASH2_BLOCK: usize = 8;

/// Maximum speculative tokens drafted in one DFlash 2 block (`DFLASH2_BLOCK - 1`).
pub const MAX_QWEN4_DFLASH2_DRAFT: usize = DFLASH2_BLOCK - 1;

/// Default speculative tokens drafted per DFlash 2 round.
pub const DEFAULT_QWEN4_DFLASH2_DRAFT: usize = MAX_QWEN4_DFLASH2_DRAFT;

/// Expected hidden width of `Qwen4-35B-A3B-Dflash2`.
pub const DFLASH2_HIDDEN: usize = 2048;

/// Attention head dimension of `Qwen4-35B-A3B-Dflash2`.
pub const DFLASH2_HEAD_DIM: usize = 128;

/// Channels sharing one dynamic convolution coefficient.
pub const DFLASH2_CONV_GROUP: usize = 16;

/// Taps per dynamic convolution (current row and previous row).
pub const DFLASH2_CONV_TAPS: usize = 2;

/// Selector codebook rank.
pub const DFLASH2_SELECTOR_RANK: usize = 256;

/// Candidates evaluated per draft step by the selector.
pub const DFLASH2_SELECTOR_TOP_K: usize = 16;

const _: () = assert!(DFLASH2_SELECTOR_TOP_K == TOP_K);

/// Grouped dynamic convolution weights wrapping a DFlash 2 sublayer.
#[derive(Debug)]
pub struct Qwen4Dflash2ConvWeights {
    /// Base convolution kernel, BF16 `[2, 2, hidden]` (`[side, tap, channel]`).
    pub base_kernel: CudaSlice<bf16>,
    /// Coefficient projection, BF16 `[conv_coeffs, hidden]` (dropped when quantized to FP8).
    pub kernel_projection: Option<CudaSlice<bf16>>,
    /// Optional per-row FP8 copy of `kernel_projection`.
    pub kernel_projection_fp8: Option<Qwen4Fp8Matrix>,
}

/// Optional per-row FP8 decode copies of a DFlash 2 layer's 7 dense projections.
#[derive(Debug)]
pub struct Qwen4Dflash2LayerFp8 {
    /// FP8 `q_proj` (`[q_dim, hidden]`).
    pub q: Qwen4Fp8Matrix,
    /// FP8 `k_proj` (`[kv_dim, hidden]`).
    pub k: Qwen4Fp8Matrix,
    /// FP8 `v_proj` (`[kv_dim, hidden]`).
    pub v: Qwen4Fp8Matrix,
    /// FP8 `o_proj` (`[hidden, q_dim]`).
    pub o: Qwen4Fp8Matrix,
    /// FP8 `gate_proj` (`[inter, hidden]`).
    pub gate: Qwen4Fp8Matrix,
    /// FP8 `up_proj` (`[inter, hidden]`).
    pub up: Qwen4Fp8Matrix,
    /// FP8 `down_proj` (`[hidden, inter]`).
    pub down: Qwen4Fp8Matrix,
}

/// One decoder layer of Qwen 4 DFlash 2.
#[derive(Debug)]
pub struct Qwen4Dflash2LayerWeights {
    /// Standard RMSNorm weight before attention, BF16 `[hidden]`.
    pub input_layernorm: CudaSlice<bf16>,
    /// Standard RMSNorm weight before MLP, BF16 `[hidden]`.
    pub post_attention_layernorm: CudaSlice<bf16>,
    /// Dynamic convolution around attention.
    pub attention_conv: Qwen4Dflash2ConvWeights,
    /// Dynamic convolution around MLP.
    pub mlp_conv: Qwen4Dflash2ConvWeights,
    /// Query projection, BF16 `[q_dim, hidden]` (dropped when quantized to FP8).
    pub q_proj: Option<CudaSlice<bf16>>,
    /// Key projection, BF16 `[kv_dim, hidden]` (retained for chunked prefill commit).
    pub k_proj: CudaSlice<bf16>,
    /// Value projection, BF16 `[kv_dim, hidden]` (retained for chunked prefill commit).
    pub v_proj: CudaSlice<bf16>,
    /// Output projection, BF16 `[hidden, q_dim]` (dropped when quantized to FP8).
    pub o_proj: Option<CudaSlice<bf16>>,
    /// Per-head standard RMSNorm for queries, BF16 `[128]`.
    pub q_norm: CudaSlice<bf16>,
    /// Per-head standard RMSNorm for keys, BF16 `[128]`.
    pub k_norm: CudaSlice<bf16>,
    /// MLP gate projection, BF16 `[inter, hidden]` (dropped when quantized to FP8).
    pub gate_proj: Option<CudaSlice<bf16>>,
    /// MLP up projection, BF16 `[inter, hidden]` (dropped when quantized to FP8).
    pub up_proj: Option<CudaSlice<bf16>>,
    /// MLP down projection, BF16 `[hidden, inter]` (dropped when quantized to FP8).
    pub down_proj: Option<CudaSlice<bf16>>,
    /// Optional per-row FP8 copies of all 7 projections.
    pub fp8: Option<Qwen4Dflash2LayerFp8>,
}

/// Loaded weights for `RadixArk/Qwen4-35B-A3B-Dflash2`.
#[derive(Debug)]
pub struct Qwen4Dflash2Weights {
    /// Target decoder layer indices tapped after MLP `hc_inject` (e.g. `[19, 23, 27, 31, 35]`).
    pub target_layer_ids: Vec<usize>,
    /// Mask token ID filling rows `1..8` of the draft block (e.g. `248077`).
    pub mask_token_id: usize,
    /// Vocabulary size (`248320`).
    pub vocab_size: usize,
    /// Hidden size (`2048`).
    pub hidden_size: usize,
    /// MLP intermediate width (`6144`).
    pub intermediate_size: usize,
    /// Number of query heads (`16`).
    pub num_attention_heads: usize,
    /// Number of KV heads (`2`).
    pub num_key_value_heads: usize,
    /// Per-head dimension (`128`).
    pub head_dim: usize,
    /// Attention sliding window (`2048`).
    pub sliding_window: usize,
    /// RoPE base (`10_000_000.0`).
    pub rope_theta: f64,
    /// Standard RMSNorm epsilon (`1e-6`).
    pub rms_norm_eps: f32,
    /// Whether the drafter was trained with causal within-block attention (`is_causal` in config).
    pub is_causal: bool,
    /// Context tap projection, BF16 `[hidden, num_taps * hidden]`.
    pub fc: CudaSlice<bf16>,
    /// Optional per-row FP8 copy of `fc` (used for `rows in 1..=8` commits).
    pub fc_fp8: Option<Qwen4Fp8Matrix>,
    /// Standard RMSNorm after `fc`, BF16 `[hidden]`.
    pub hidden_norm: CudaSlice<bf16>,
    /// Final standard RMSNorm of the draft decoder, BF16 `[hidden]`.
    pub norm: CudaSlice<bf16>,
    /// Draft decoder layers (`len == 5`).
    pub layers: Vec<Qwen4Dflash2LayerWeights>,
    /// Selector hidden projection, BF16 `[256, hidden]` (dropped when quantized to FP8).
    pub selector_hidden_proj: Option<CudaSlice<bf16>>,
    /// Optional per-row FP8 copy of `selector_hidden_proj`.
    pub selector_hidden_proj_fp8: Option<Qwen4Fp8Matrix>,
    /// Predecessor codebook, BF16 `[vocab_size, 256]` in pinned mapped host RAM (0 VRAM).
    pub selector_predecessor: HostMapped<bf16>,
    /// Successor codebook, BF16 `[vocab_size, 256]` in pinned mapped host RAM (0 VRAM).
    pub selector_successor: HostMapped<bf16>,
}

struct DflashLoader<'a> {
    checkpoint: &'a Checkpoint,
    stream: &'a Arc<CudaStream>,
}

impl DflashLoader<'_> {
    fn bf16_host(&self, name: &str, expected_shape: &[usize]) -> anyhow::Result<Vec<bf16>> {
        let entry = self
            .checkpoint
            .get(name)
            .with_context(|| format!("{name} missing from DFlash 2 checkpoint"))?;
        ensure!(
            entry.dtype == Dtype::BF16,
            "{name} has dtype {:?}, expected BF16",
            entry.dtype
        );
        ensure!(
            entry.shape == expected_shape,
            "{name} has shape {:?}, expected {expected_shape:?}",
            entry.shape
        );
        let bytes = self.checkpoint.bytes(entry);
        let vals: Vec<bf16> = bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| bf16::from_le_bytes(c))
            .collect();
        Ok(vals)
    }

    fn bf16(&self, name: &str, expected_shape: &[usize]) -> anyhow::Result<CudaSlice<bf16>> {
        let vals = self.bf16_host(name, expected_shape)?;
        self.stream
            .clone_htod(&vals)
            .with_context(|| format!("uploading {name}"))
    }

    fn bf16_mapped(
        &self,
        name: &str,
        expected_shape: &[usize],
    ) -> anyhow::Result<HostMapped<bf16>> {
        let vals = self.bf16_host(name, expected_shape)?;
        HostMapped::new(self.stream, &vals)
            .with_context(|| format!("allocating HostMapped buffer for {name}"))
    }
}

fn json_usize(v: &Value, pointer: &str) -> anyhow::Result<usize> {
    let n = v
        .pointer(pointer)
        .and_then(Value::as_u64)
        .with_context(|| format!("DFlash 2 config.json missing integer {pointer}"))?;
    Ok(usize::try_from(n)?)
}

fn json_usize_or(v: &Value, pointer: &str, default: usize) -> anyhow::Result<usize> {
    match v.pointer(pointer) {
        Some(val) if !val.is_null() => {
            let n = val
                .as_u64()
                .with_context(|| format!("DFlash 2 config.json {pointer} is not an integer"))?;
            Ok(usize::try_from(n)?)
        }
        _ => Ok(default),
    }
}

impl Qwen4Dflash2Weights {
    /// Loads `RadixArk/Qwen4-35B-A3B-Dflash2` weights from `dir` and validates compatibility
    /// against the target `Qwen4Config`.
    ///
    /// # Errors
    ///
    /// Returns an error if `config.json` or `model.safetensors` is missing, incompatible with
    /// `target`, or fails CUDA allocation/upload.
    #[expect(
        clippy::too_many_lines,
        reason = "validates config.json fields and loads all DFlash 2 tensors explicitly"
    )]
    pub fn load(
        dir: &Path,
        target: &Qwen4Config,
        stream: &Arc<CudaStream>,
    ) -> anyhow::Result<Self> {
        let cfg_path = dir.join("config.json");
        let cfg_text = std::fs::read_to_string(&cfg_path)
            .with_context(|| format!("reading {}", cfg_path.display()))?;
        let c: Value =
            serde_json::from_str(&cfg_text).context("parsing DFlash 2 drafter config.json")?;

        if let Some(arch) = c.pointer("/architectures/0").and_then(Value::as_str) {
            ensure!(
                arch == "DFlash2DraftModel",
                "DFlash 2 drafter architecture is {arch:?}, expected DFlash2DraftModel"
            );
        }

        let hidden_size = json_usize(&c, "/hidden_size")?;
        let intermediate_size = json_usize(&c, "/intermediate_size")?;
        let num_layers = json_usize(&c, "/num_hidden_layers")?;
        let num_attention_heads = json_usize(&c, "/num_attention_heads")?;
        let num_key_value_heads = json_usize(&c, "/num_key_value_heads")?;
        let head_dim = json_usize(&c, "/head_dim")?;
        let sliding_window = json_usize(&c, "/sliding_window")?;
        let vocab_size = json_usize(&c, "/vocab_size")?;
        let block_size = json_usize_or(&c, "/dflash_config/block_size", DFLASH2_BLOCK)?;
        let conv_group = json_usize_or(&c, "/dflash_config/conv_group_size", DFLASH2_CONV_GROUP)?;
        let conv_taps = json_usize_or(&c, "/dflash_config/conv_kernel_size", DFLASH2_CONV_TAPS)?;
        let selector_rank =
            json_usize_or(&c, "/dflash_config/selector_rank", DFLASH2_SELECTOR_RANK)?;
        let selector_top_k =
            json_usize_or(&c, "/dflash_config/selector_top_k", DFLASH2_SELECTOR_TOP_K)?;
        let mask_token_id = json_usize(&c, "/dflash_config/mask_token_id")?;
        let is_causal = c
            .pointer("/is_causal")
            .and_then(Value::as_bool)
            .unwrap_or(false);

        ensure!(
            hidden_size == DFLASH2_HIDDEN && hidden_size == target.hidden_size,
            "DFlash 2 hidden_size={hidden_size} must equal {DFLASH2_HIDDEN} and target hidden_size={}",
            target.hidden_size
        );
        ensure!(
            intermediate_size > 0 && intermediate_size.is_multiple_of(16),
            "DFlash 2 intermediate_size={intermediate_size} must be a positive multiple of 16"
        );
        ensure!(
            (1..=16).contains(&num_layers),
            "DFlash 2 num_hidden_layers={num_layers} out of supported range 1..=16"
        );
        ensure!(
            head_dim == DFLASH2_HEAD_DIM,
            "DFlash 2 head_dim={head_dim}, expected {DFLASH2_HEAD_DIM}"
        );
        ensure!(
            num_attention_heads > 0
                && num_key_value_heads > 0
                && num_attention_heads.is_multiple_of(num_key_value_heads),
            "DFlash 2 invalid GQA heads: Q={num_attention_heads}, KV={num_key_value_heads}"
        );
        ensure!(
            vocab_size == target.vocab_size,
            "DFlash 2 vocab_size={vocab_size} != target vocab_size={}",
            target.vocab_size
        );
        ensure!(
            block_size == DFLASH2_BLOCK,
            "DFlash 2 block_size={block_size}, expected {DFLASH2_BLOCK}"
        );
        ensure!(
            conv_group == DFLASH2_CONV_GROUP && conv_taps == DFLASH2_CONV_TAPS,
            "DFlash 2 conv config ({conv_group}, {conv_taps}) != ({DFLASH2_CONV_GROUP}, {DFLASH2_CONV_TAPS})"
        );
        ensure!(
            selector_rank == DFLASH2_SELECTOR_RANK && selector_top_k == DFLASH2_SELECTOR_TOP_K,
            "DFlash 2 selector config ({selector_rank}, {selector_top_k}) != ({DFLASH2_SELECTOR_RANK}, {DFLASH2_SELECTOR_TOP_K})"
        );
        ensure!(
            mask_token_id < vocab_size,
            "DFlash 2 mask_token_id={mask_token_id} >= vocab_size={vocab_size}"
        );
        if let Some(gemma) = c.get("use_gemma_norm").and_then(Value::as_bool) {
            ensure!(
                !gemma,
                "Qwen 4 DFlash 2 expects standard RMSNorm (use_gemma_norm=false)"
            );
        }

        let rope_theta = c
            .pointer("/rope_parameters/rope_theta")
            .or_else(|| c.get("rope_theta"))
            .and_then(Value::as_f64)
            .unwrap_or(10_000_000.0);
        let rms_norm_eps = c
            .get("rms_norm_eps")
            .and_then(Value::as_f64)
            .unwrap_or(1e-6) as f32;

        let target_layer_ids: Vec<usize> = c
            .pointer("/dflash_config/target_layer_ids")
            .and_then(Value::as_array)
            .context("DFlash 2 config.json missing dflash_config.target_layer_ids")?
            .iter()
            .map(|x| {
                let id = usize::try_from(
                    x.as_u64()
                        .context("DFlash 2 target_layer_ids entry is not an integer")?,
                )?;
                ensure!(
                    id < target.num_hidden_layers,
                    "DFlash 2 target_layer_id {id} >= target num_hidden_layers {}",
                    target.num_hidden_layers
                );
                Ok(id)
            })
            .collect::<anyhow::Result<_>>()?;
        ensure!(
            !target_layer_ids.is_empty(),
            "DFlash 2 target_layer_ids cannot be empty"
        );

        let checkpoint = Checkpoint::open(dir)?;
        let loader = DflashLoader {
            checkpoint: &checkpoint,
            stream,
        };

        let num_taps = target_layer_ids.len();
        let q_dim = num_attention_heads * head_dim;
        let kv_dim = num_key_value_heads * head_dim;
        let conv_coeffs = 2 * DFLASH2_CONV_TAPS * (hidden_size / DFLASH2_CONV_GROUP);

        let fc = loader.bf16("fc.weight", &[hidden_size, num_taps * hidden_size])?;
        let hidden_norm = loader.bf16("hidden_norm.weight", &[hidden_size])?;
        let norm = loader.bf16("norm.weight", &[hidden_size])?;

        let mut layers = Vec::with_capacity(num_layers);
        for l in 0..num_layers {
            let p = format!("layers.{l}.");
            let attn = format!("{p}self_attn.");
            let load_conv = |name: &str| -> anyhow::Result<Qwen4Dflash2ConvWeights> {
                Ok(Qwen4Dflash2ConvWeights {
                    base_kernel: loader.bf16(
                        &format!("{p}{name}.base_kernel"),
                        &[2, DFLASH2_CONV_TAPS, hidden_size],
                    )?,
                    kernel_projection: Some(loader.bf16(
                        &format!("{p}{name}.kernel_projection.weight"),
                        &[conv_coeffs, hidden_size],
                    )?),
                    kernel_projection_fp8: None,
                })
            };
            layers.push(Qwen4Dflash2LayerWeights {
                input_layernorm: loader
                    .bf16(&format!("{p}input_layernorm.weight"), &[hidden_size])?,
                post_attention_layernorm: loader.bf16(
                    &format!("{p}post_attention_layernorm.weight"),
                    &[hidden_size],
                )?,
                attention_conv: load_conv("attention_conv")?,
                mlp_conv: load_conv("mlp_conv")?,
                q_proj: Some(loader.bf16(&format!("{attn}q_proj.weight"), &[q_dim, hidden_size])?),
                k_proj: loader.bf16(&format!("{attn}k_proj.weight"), &[kv_dim, hidden_size])?,
                v_proj: loader.bf16(&format!("{attn}v_proj.weight"), &[kv_dim, hidden_size])?,
                o_proj: Some(loader.bf16(&format!("{attn}o_proj.weight"), &[hidden_size, q_dim])?),
                q_norm: loader.bf16(&format!("{attn}q_norm.weight"), &[head_dim])?,
                k_norm: loader.bf16(&format!("{attn}k_norm.weight"), &[head_dim])?,
                gate_proj: Some(loader.bf16(
                    &format!("{p}mlp.gate_proj.weight"),
                    &[intermediate_size, hidden_size],
                )?),
                up_proj: Some(loader.bf16(
                    &format!("{p}mlp.up_proj.weight"),
                    &[intermediate_size, hidden_size],
                )?),
                down_proj: Some(loader.bf16(
                    &format!("{p}mlp.down_proj.weight"),
                    &[hidden_size, intermediate_size],
                )?),
                fp8: None,
            });
        }

        let selector_hidden_proj = Some(loader.bf16(
            "candidate_selector.hidden_projection.weight",
            &[DFLASH2_SELECTOR_RANK, hidden_size],
        )?);
        let selector_predecessor = loader.bf16_mapped(
            "candidate_selector.predecessor_codebook",
            &[vocab_size, DFLASH2_SELECTOR_RANK],
        )?;
        let selector_successor = loader.bf16_mapped(
            "candidate_selector.successor_codebook",
            &[vocab_size, DFLASH2_SELECTOR_RANK],
        )?;

        Ok(Self {
            target_layer_ids,
            mask_token_id,
            vocab_size,
            hidden_size,
            intermediate_size,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            sliding_window,
            rope_theta,
            rms_norm_eps,
            is_causal,
            fc,
            fc_fp8: None,
            hidden_norm,
            norm,
            layers,
            selector_hidden_proj,
            selector_hidden_proj_fp8: None,
            selector_predecessor,
            selector_successor,
        })
    }

    /// Quantizes DFlash 2's dense weights (`fc`, layer projections, conv projections, and
    /// selector `hidden_projection`) to per-row FP8-E4M3 for fast `rows <= 8` draft & commit.
    ///
    /// Retains BF16 copies only for `fc`, `k_proj`, and `v_proj` (needed when committing
    /// long prompt chunks with `rows > 8`), dropping BF16 copies of block-only projections to
    /// save VRAM.
    ///
    /// # Errors
    ///
    /// Returns an error if FP8 allocation or quantization fails.
    pub fn quantize_fp8_decode(
        &mut self,
        ops: &Qwen4Ops,
        stream: &Arc<CudaStream>,
    ) -> anyhow::Result<()> {
        let h = self.hidden_size;
        let inter = self.intermediate_size;
        let q_dim = self.num_attention_heads * self.head_dim;
        let kv_dim = self.num_key_value_heads * self.head_dim;
        let fc_k = self.target_layer_ids.len() * h;
        let conv_coeffs = 2 * DFLASH2_CONV_TAPS * (h / DFLASH2_CONV_GROUP);

        self.fc_fp8 = Some(Qwen4Fp8Matrix::from_bf16(ops, stream, &self.fc, h, fc_k)?);

        let mut to_drop: Vec<CudaSlice<bf16>> = Vec::new();
        for lw in &mut self.layers {
            if let Some(proj) = lw.attention_conv.kernel_projection.take() {
                lw.attention_conv.kernel_projection_fp8 = Some(Qwen4Fp8Matrix::from_bf16(
                    ops,
                    stream,
                    &proj,
                    conv_coeffs,
                    h,
                )?);
                to_drop.push(proj);
            }
            if let Some(proj) = lw.mlp_conv.kernel_projection.take() {
                lw.mlp_conv.kernel_projection_fp8 = Some(Qwen4Fp8Matrix::from_bf16(
                    ops,
                    stream,
                    &proj,
                    conv_coeffs,
                    h,
                )?);
                to_drop.push(proj);
            }
            if let (Some(q_proj), Some(o_proj), Some(gate_proj), Some(up_proj), Some(down_proj)) = (
                lw.q_proj.take(),
                lw.o_proj.take(),
                lw.gate_proj.take(),
                lw.up_proj.take(),
                lw.down_proj.take(),
            ) {
                lw.fp8 = Some(Qwen4Dflash2LayerFp8 {
                    q: Qwen4Fp8Matrix::from_bf16(ops, stream, &q_proj, q_dim, h)?,
                    k: Qwen4Fp8Matrix::from_bf16(ops, stream, &lw.k_proj, kv_dim, h)?,
                    v: Qwen4Fp8Matrix::from_bf16(ops, stream, &lw.v_proj, kv_dim, h)?,
                    o: Qwen4Fp8Matrix::from_bf16(ops, stream, &o_proj, h, q_dim)?,
                    gate: Qwen4Fp8Matrix::from_bf16(ops, stream, &gate_proj, inter, h)?,
                    up: Qwen4Fp8Matrix::from_bf16(ops, stream, &up_proj, inter, h)?,
                    down: Qwen4Fp8Matrix::from_bf16(ops, stream, &down_proj, h, inter)?,
                });
                to_drop.extend([q_proj, o_proj, gate_proj, up_proj, down_proj]);
            }
        }
        if let Some(hp) = self.selector_hidden_proj.take() {
            self.selector_hidden_proj_fp8 = Some(Qwen4Fp8Matrix::from_bf16(
                ops,
                stream,
                &hp,
                DFLASH2_SELECTOR_RANK,
                h,
            )?);
            to_drop.push(hp);
        }

        // Wait for quantization kernels to complete before releasing replaced BF16 buffers.
        stream.synchronize()?;
        drop(to_drop);
        Ok(())
    }

    /// Whether dense weights have been quantized to per-row FP8.
    #[must_use]
    pub const fn has_fp8_dense(&self) -> bool {
        self.fc_fp8.is_some()
    }

    /// Ring slots per layer (`sliding_window + DFLASH2_BLOCK`).
    #[must_use]
    pub const fn ring_slots(&self) -> usize {
        self.sliding_window + DFLASH2_BLOCK
    }
}

/// Dense projection helper for DFlash 2: uses FP8 GEMV (`gemv_fp8` for `rows == 1, k <= 8192`,
/// `gemv_fp8_rows` for `rows in 1..=8`) when FP8 weights exist, falling back to cuBLAS BF16 GEMM.
#[expect(
    clippy::too_many_arguments,
    reason = "shared dispatch helper for DFlash 2 BF16 and FP8 dense projections"
)]
fn dflash2_proj(
    linear: &DenseLinear,
    ops: &Qwen4Ops,
    stream: &Arc<CudaStream>,
    bf16_w: Option<&CudaSlice<bf16>>,
    fp8_w: Option<&Qwen4Fp8Matrix>,
    x: &impl DeviceIn<bf16>,
    out: &mut impl DeviceOut<bf16>,
    rows: usize,
    n: usize,
    k: usize,
) -> anyhow::Result<()> {
    if let Some(f) = fp8_w {
        if rows == 1 && k <= 8192 {
            return ops.gemv_fp8(stream, &f.q, &f.scale, x, out, n, k);
        }
        if (1..=8).contains(&rows) {
            return ops.gemv_fp8_rows(stream, &f.q, &f.scale, x, out, rows, n, k);
        }
    }
    let w = bf16_w.context("DFlash 2 BF16 projection weight unavailable for rows > 8")?;
    let xv = x.view();
    let mut ov = out.view_mut();
    linear.gemm_bf16(stream, &mut [Bf16Proj::new(w, &xv, &mut ov)], rows)
}

/// Device buffers, sliding KV rings, and captured CUDA graphs for Qwen 4 DFlash 2 drafting.
pub(crate) struct Qwen4Dflash2Runtime {
    pub(crate) weights: Qwen4Dflash2Weights,
    draft_kernels: DraftKernels,
    /// Precomputed RoPE frequencies `1 / theta^(2i/128)` (`[64]`).
    inv_freq: CudaSlice<f32>,
    /// Per-layer sliding K rings, BF16 `[ring_slots, kv_heads, 128]`.
    k_rings: Vec<CudaSlice<bf16>>,
    /// Per-layer sliding V rings, BF16 `[ring_slots, kv_heads, 128]`.
    v_rings: Vec<CudaSlice<bf16>>,
    /// Whether the 8-row draft block uses causal attention (default `false`: bidirectional).
    pub(crate) causal_block: bool,
    /// Draft temperature calibration multiplier `alpha = T_draft / T_target` for coupled sampling.
    temp_scale: f32,
    /// Tap staging buffer for prefill / single-token decode (`[max_chunk, num_taps, hidden]`).
    pub(crate) prefill_taps: CudaSlice<bf16>,
    /// Tap staging buffer for speculative verify (`[MAX_QWEN4_VERIFY, num_taps, hidden]`).
    pub(crate) verify_taps: CudaSlice<bf16>,
    // Context commit scratch
    commit_pos_dev: CudaSlice<i32>,
    commit_raw: CudaSlice<bf16>,
    commit_normed: CudaSlice<bf16>,
    commit_k: CudaSlice<bf16>,
    commit_v: CudaSlice<bf16>,
    /// Captured post-verify tap commit graphs keyed on `keep` (`1..=MAX_QWEN4_VERIFY`).
    commit_graphs: GraphCache<usize>,
    // Block draft scratch (`rows = 8`)
    block_pos_dev: CudaSlice<i32>,
    select_control: CudaSlice<i32>,
    select_race: CudaSlice<u32>,
    residual: CudaSlice<bf16>,
    h: CudaSlice<bf16>,
    y: CudaSlice<bf16>,
    conv_coef_attn: CudaSlice<bf16>,
    conv_coef_mlp: CudaSlice<bf16>,
    conv_in: CudaSlice<bf16>,
    q: CudaSlice<bf16>,
    k: CudaSlice<bf16>,
    v: CudaSlice<bf16>,
    attn: CudaSlice<bf16>,
    o: CudaSlice<bf16>,
    gate: CudaSlice<bf16>,
    up: CudaSlice<bf16>,
    act: CudaSlice<bf16>,
    mlp: CudaSlice<bf16>,
    // Candidate selector scratch
    draft_logits: CudaSlice<bf16>,
    topk_scratch: TopkScratch,
    cand: CudaSlice<i32>,
    unary: CudaSlice<f32>,
    hp: CudaSlice<bf16>,
    draft_ids: CudaSlice<i32>,
    confidence: CudaSlice<f32>,
    /// Captured DFlash 2 draft graphs keyed on `(steps, causal_block)`.
    draft_graphs: GraphCache<(usize, bool)>,
}

impl Qwen4Dflash2Runtime {
    pub(crate) fn new(
        gpu: &Gpu,
        weights: Qwen4Dflash2Weights,
        max_chunk: usize,
        causal_block: bool,
    ) -> anyhow::Result<Self> {
        let stream = gpu.stream();
        let draft_kernels = DraftKernels::load(gpu.context())?;

        let h = weights.hidden_size;
        let inter = weights.intermediate_size;
        let q_dim = weights.num_attention_heads * weights.head_dim;
        let kv_dim = weights.num_key_value_heads * weights.head_dim;
        let ring_slots = weights.ring_slots();
        let num_taps = weights.target_layer_ids.len();
        let conv_coeffs = 2 * DFLASH2_CONV_TAPS * (h / DFLASH2_CONV_GROUP);

        let inv_freq = stream.clone_htod(&rope_inv_freq_theta(weights.rope_theta))?;
        let mut k_rings = Vec::with_capacity(weights.layers.len());
        let mut v_rings = Vec::with_capacity(weights.layers.len());
        for _ in 0..weights.layers.len() {
            k_rings.push(stream.alloc_zeros::<bf16>(ring_slots * kv_dim)?);
            v_rings.push(stream.alloc_zeros::<bf16>(ring_slots * kv_dim)?);
        }

        let commit_cap = max_chunk.max(MAX_QWEN4_VERIFY);
        Ok(Self {
            prefill_taps: stream.alloc_zeros::<bf16>(commit_cap * num_taps * h)?,
            verify_taps: stream.alloc_zeros::<bf16>(MAX_QWEN4_VERIFY * num_taps * h)?,
            commit_pos_dev: stream.alloc_zeros::<i32>(1)?,
            commit_raw: stream.alloc_zeros::<bf16>(commit_cap * h)?,
            commit_normed: stream.alloc_zeros::<bf16>(commit_cap * h)?,
            commit_k: stream.alloc_zeros::<bf16>(commit_cap * kv_dim)?,
            commit_v: stream.alloc_zeros::<bf16>(commit_cap * kv_dim)?,
            commit_graphs: GraphCache::default(),
            block_pos_dev: stream.alloc_zeros::<i32>(1)?,
            select_control: stream.alloc_zeros::<i32>(CONTROL)?,
            select_race: stream.alloc_zeros::<u32>(RACE_WORDS)?,
            residual: stream.alloc_zeros::<bf16>(DFLASH2_BLOCK * h)?,
            h: stream.alloc_zeros::<bf16>(DFLASH2_BLOCK * h)?,
            y: stream.alloc_zeros::<bf16>(DFLASH2_BLOCK * h)?,
            conv_coef_attn: stream.alloc_zeros::<bf16>(DFLASH2_BLOCK * conv_coeffs)?,
            conv_coef_mlp: stream.alloc_zeros::<bf16>(DFLASH2_BLOCK * conv_coeffs)?,
            conv_in: stream.alloc_zeros::<bf16>(DFLASH2_BLOCK * h)?,
            q: stream.alloc_zeros::<bf16>(DFLASH2_BLOCK * q_dim)?,
            k: stream.alloc_zeros::<bf16>(DFLASH2_BLOCK * kv_dim)?,
            v: stream.alloc_zeros::<bf16>(DFLASH2_BLOCK * kv_dim)?,
            attn: stream.alloc_zeros::<bf16>(DFLASH2_BLOCK * q_dim)?,
            o: stream.alloc_zeros::<bf16>(DFLASH2_BLOCK * h)?,
            gate: stream.alloc_zeros::<bf16>(DFLASH2_BLOCK * inter)?,
            up: stream.alloc_zeros::<bf16>(DFLASH2_BLOCK * inter)?,
            act: stream.alloc_zeros::<bf16>(DFLASH2_BLOCK * inter)?,
            mlp: stream.alloc_zeros::<bf16>(DFLASH2_BLOCK * h)?,
            draft_logits: stream
                .alloc_zeros::<bf16>(MAX_QWEN4_DFLASH2_DRAFT * weights.vocab_size)?,
            topk_scratch: TopkScratch::new(stream)?,
            cand: stream.alloc_zeros::<i32>(MAX_QWEN4_DFLASH2_DRAFT * TOP_K)?,
            unary: stream.alloc_zeros::<f32>(MAX_QWEN4_DFLASH2_DRAFT * TOP_K)?,
            hp: stream.alloc_zeros::<bf16>(MAX_QWEN4_DFLASH2_DRAFT * DFLASH2_SELECTOR_RANK)?,
            draft_ids: stream.alloc_zeros::<i32>(MAX_QWEN4_DFLASH2_DRAFT)?,
            confidence: stream.alloc_zeros::<f32>(MAX_QWEN4_DFLASH2_DRAFT)?,
            draft_graphs: GraphCache::default(),
            weights,
            draft_kernels,
            inv_freq,
            k_rings,
            v_rings,
            causal_block,
            temp_scale: DEFAULT_DRAFT_TEMP_SCALE,
        })
    }

    pub(crate) fn reset(&mut self, stream: &Arc<CudaStream>) -> anyhow::Result<()> {
        stream.memset_zeros(&mut self.block_pos_dev)?;
        stream.memset_zeros(&mut self.commit_pos_dev)?;
        for ring in &mut self.k_rings {
            stream.memset_zeros(ring)?;
        }
        for ring in &mut self.v_rings {
            stream.memset_zeros(ring)?;
        }
        Ok(())
    }

    /// Returns the tap slot index `0..num_taps` if `layer` is one of `target_layer_ids`.
    #[must_use]
    pub(crate) fn tap_index(&self, layer: usize) -> Option<usize> {
        self.weights
            .target_layer_ids
            .iter()
            .position(|&id| id == layer)
    }

    /// Commits `rows` target tap rows starting at global position `start_pos` from `self.prefill_taps`
    /// starting at row `row_offset` into all 5 layers' sliding KV rings.
    pub(crate) fn commit_prefill_taps(
        &mut self,
        stream: &Arc<CudaStream>,
        linear: &DenseLinear,
        ops: &Qwen4Ops,
        row_offset: usize,
        rows: usize,
        start_pos: usize,
    ) -> anyhow::Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let pos_i32 = i32::try_from(start_pos)?;
        stream.memcpy_htod(&[pos_i32], &mut self.commit_pos_dev)?;
        let row_elems = self.weights.target_layer_ids.len() * self.weights.hidden_size;
        let start_elem = row_offset * row_elems;
        let end_elem = (row_offset + rows) * row_elems;
        let taps_view = self.prefill_taps.slice(start_elem..end_elem);
        Self::commit_taps_body(
            stream,
            linear,
            ops,
            &self.weights,
            &self.inv_freq,
            &self.commit_pos_dev,
            &taps_view,
            &mut self.commit_raw,
            &mut self.commit_normed,
            &mut self.commit_k,
            &mut self.commit_v,
            &mut self.k_rings,
            &mut self.v_rings,
            rows,
        )
    }

    /// Commits `keep` (`1..=MAX_QWEN4_VERIFY`) verified target tap rows from `self.verify_taps`
    /// starting at global position `start_pos` using a captured CUDA graph.
    pub(crate) fn commit_verify_taps(
        &mut self,
        stream: &Arc<CudaStream>,
        linear: &DenseLinear,
        ops: &Qwen4Ops,
        keep: usize,
        start_pos: usize,
    ) -> anyhow::Result<()> {
        ensure!(
            (1..=MAX_QWEN4_VERIFY).contains(&keep),
            "commit_verify_taps keep={keep} out of range 1..={MAX_QWEN4_VERIFY}"
        );
        let pos_i32 = i32::try_from(start_pos)?;
        stream.memcpy_htod(&[pos_i32], &mut self.commit_pos_dev)?;
        if !self.commit_graphs.contains_key(&keep) {
            let label = format!("qwen4_dflash2_commit_k{keep}");
            let s = Arc::clone(stream);
            let row_elems = self.weights.target_layer_ids.len() * self.weights.hidden_size;
            let taps_view = self.verify_taps.slice(..keep * row_elems);
            let graph = capture_graph(&s, &label, || {
                Self::commit_taps_body(
                    &s,
                    linear,
                    ops,
                    &self.weights,
                    &self.inv_freq,
                    &self.commit_pos_dev,
                    &taps_view,
                    &mut self.commit_raw,
                    &mut self.commit_normed,
                    &mut self.commit_k,
                    &mut self.commit_v,
                    &mut self.k_rings,
                    &mut self.v_rings,
                    keep,
                )
            })
            .with_context(|| format!("capturing {label}"))?;
            self.commit_graphs.insert(keep, graph);
        }
        self.commit_graphs.launch(&keep)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "takes disjoint field borrows so capture_graph can own self cleanly"
    )]
    fn commit_taps_body(
        stream: &Arc<CudaStream>,
        linear: &DenseLinear,
        ops: &Qwen4Ops,
        weights: &Qwen4Dflash2Weights,
        inv_freq: &CudaSlice<f32>,
        commit_pos_dev: &CudaSlice<i32>,
        taps: &CudaView<'_, bf16>,
        commit_raw: &mut CudaSlice<bf16>,
        commit_normed: &mut CudaSlice<bf16>,
        commit_k: &mut CudaSlice<bf16>,
        commit_v: &mut CudaSlice<bf16>,
        k_rings: &mut [CudaSlice<bf16>],
        v_rings: &mut [CudaSlice<bf16>],
        rows: usize,
    ) -> anyhow::Result<()> {
        let h = weights.hidden_size;
        let fc_k = weights.target_layer_ids.len() * h;
        let kv_dim = weights.num_key_value_heads * weights.head_dim;
        let ring_slots = weights.ring_slots();
        let eps = weights.rms_norm_eps;

        dflash2_proj(
            linear,
            ops,
            stream,
            Some(&weights.fc),
            weights.fc_fp8.as_ref(),
            taps,
            &mut commit_raw.slice_mut(..rows * h),
            rows,
            h,
            fc_k,
        )?;
        ops.dflash2_rms_norm(
            stream,
            &commit_raw.slice(..rows * h),
            &weights.hidden_norm,
            &mut commit_normed.slice_mut(..rows * h),
            rows,
            h,
            eps,
        )?;

        let normed = commit_normed.slice(..rows * h);
        for (l, lw) in weights.layers.iter().enumerate() {
            let mut k_out = commit_k.slice_mut(..rows * kv_dim);
            let mut v_out = commit_v.slice_mut(..rows * kv_dim);
            if rows <= 8
                && let Some(fp8) = &lw.fp8
            {
                dflash2_proj(
                    linear,
                    ops,
                    stream,
                    Some(&lw.k_proj),
                    Some(&fp8.k),
                    &normed,
                    &mut k_out,
                    rows,
                    kv_dim,
                    h,
                )?;
                dflash2_proj(
                    linear,
                    ops,
                    stream,
                    Some(&lw.v_proj),
                    Some(&fp8.v),
                    &normed,
                    &mut v_out,
                    rows,
                    kv_dim,
                    h,
                )?;
            } else {
                linear.gemm_bf16(
                    stream,
                    &mut [
                        Bf16Proj::new(&lw.k_proj, &normed, &mut k_out),
                        Bf16Proj::new(&lw.v_proj, &normed, &mut v_out),
                    ],
                    rows,
                )?;
            }
            ops.dflash2_rope_store(
                stream,
                None,
                &commit_k.slice(..rows * kv_dim),
                &commit_v.slice(..rows * kv_dim),
                None,
                &lw.k_norm,
                inv_freq,
                &mut k_rings[l],
                &mut v_rings[l],
                commit_pos_dev,
                rows,
                0,
                weights.num_key_value_heads,
                ring_slots,
                eps,
            )?;
        }
        Ok(())
    }

    /// Runs one captured DFlash 2 block draft anchored at `(anchor_pos, root_token)` and returns
    /// `steps` (`1..=7`) proposed draft tokens.
    #[expect(
        clippy::too_many_arguments,
        reason = "takes target shared embed and lm_head without coupling runtime to Qwen4Weights"
    )]
    pub(crate) fn draft_round(
        &mut self,
        stream: &Arc<CudaStream>,
        linear: &DenseLinear,
        ops: &Qwen4Ops,
        embed: &HostMapped<bf16>,
        lm_head: Option<&CudaSlice<bf16>>,
        lm_head_fp8: Option<&Qwen4Fp8Matrix>,
        anchor_pos: usize,
        root_token: u32,
        steps: usize,
        sampling: Sampling,
    ) -> anyhow::Result<[u32; MAX_QWEN4_DFLASH2_DRAFT]> {
        ensure!(
            (1..=MAX_QWEN4_DFLASH2_DRAFT).contains(&steps),
            "DFlash 2 draft steps={steps} out of range 1..={MAX_QWEN4_DFLASH2_DRAFT}"
        );
        let pos_i32 = i32::try_from(anchor_pos)?;
        let root_i32 = i32::try_from(root_token)?;
        // `draft_select`'s `step_race` hashes position `control[0] + control_rows(control) + e + 1`.
        // Setting `control = [anchor_pos - 1, 0, root_token]` aligns step `e` with target verify
        // row `e` at position `anchor_pos + e`.
        let control = [pos_i32 - 1, 0, root_i32];
        let race = race_words_sampling(sampling, self.temp_scale);
        stream.memcpy_htod(&[pos_i32], &mut self.block_pos_dev)?;
        stream.memcpy_htod(&control, &mut self.select_control)?;
        stream.memcpy_htod(&race, &mut self.select_race)?;

        let key = (steps, self.causal_block);
        if !self.draft_graphs.contains_key(&key) {
            let label = format!("qwen4_dflash2_draft_k{steps}_c{}", usize::from(key.1));
            let s = Arc::clone(stream);
            let graph = capture_graph(&s, &label, || {
                self.draft_forward(&s, linear, ops, embed, lm_head, lm_head_fp8, steps)
            })
            .with_context(|| format!("capturing {label}"))?;
            self.draft_graphs.insert(key, graph);
        }
        self.draft_graphs.launch(&key)?;

        let mut raw = [0i32; MAX_QWEN4_DFLASH2_DRAFT];
        stream.memcpy_dtoh(&self.draft_ids.slice(..steps), &mut raw[..steps])?;
        stream.synchronize()?;
        let mut out = [0u32; MAX_QWEN4_DFLASH2_DRAFT];
        for (dst, &src) in out.iter_mut().zip(&raw[..steps]) {
            *dst = u32::try_from(src)?;
        }
        Ok(out)
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "keeps full 5-layer DFlash 2 block + selector graph capture order explicit"
    )]
    fn draft_forward(
        &mut self,
        stream: &Arc<CudaStream>,
        linear: &DenseLinear,
        ops: &Qwen4Ops,
        embed: &HostMapped<bf16>,
        lm_head: Option<&CudaSlice<bf16>>,
        lm_head_fp8: Option<&Qwen4Fp8Matrix>,
        steps: usize,
    ) -> anyhow::Result<()> {
        let w = &self.weights;
        let h = w.hidden_size;
        let inter = w.intermediate_size;
        let q_heads = w.num_attention_heads;
        let kv_heads = w.num_key_value_heads;
        let q_dim = q_heads * w.head_dim;
        let kv_dim = kv_heads * w.head_dim;
        let conv_coeffs = 2 * DFLASH2_CONV_TAPS * (h / DFLASH2_CONV_GROUP);
        let vocab = w.vocab_size;
        let ring_slots = w.ring_slots();
        let eps = w.rms_norm_eps;
        let num_layers = w.layers.len();

        // 1. Block input: row 0 = raw embed[anchor], rows 1..8 = raw embed[mask_token_id].
        ops.dflash2_block_input(
            stream,
            &self.select_control.slice(2..3),
            embed.slice(),
            vocab,
            w.mask_token_id,
            &mut self.residual,
            DFLASH2_BLOCK,
            h,
        )?;
        ops.dflash2_rms_norm(
            stream,
            &self.residual,
            &w.layers[0].input_layernorm,
            &mut self.h,
            DFLASH2_BLOCK,
            h,
            eps,
        )?;

        // 2. 5 sliding-window transformer layers with 2-tap grouped dynamic convolutions.
        for l in 0..num_layers {
            if l > 0 {
                ops.dflash2_conv_add_rms_norm(
                    stream,
                    &self.mlp,
                    &self.conv_coef_mlp,
                    &w.layers[l - 1].mlp_conv.base_kernel,
                    &mut self.residual,
                    &w.layers[l].input_layernorm,
                    &mut self.h,
                    DFLASH2_BLOCK,
                    h,
                    DFLASH2_CONV_GROUP,
                    eps,
                )?;
            }

            let lw = &w.layers[l];

            // Attention input conv (side 0)
            dflash2_proj(
                linear,
                ops,
                stream,
                lw.attention_conv.kernel_projection.as_ref(),
                lw.attention_conv.kernel_projection_fp8.as_ref(),
                &self.h,
                &mut self.conv_coef_attn,
                DFLASH2_BLOCK,
                conv_coeffs,
                h,
            )?;
            ops.dflash2_conv(
                stream,
                &self.h,
                &self.conv_coef_attn,
                0,
                &lw.attention_conv.base_kernel,
                &mut self.conv_in,
                DFLASH2_BLOCK,
                h,
                DFLASH2_CONV_GROUP,
            )?;

            // Q, K, V projections
            if let Some(fp8) = &lw.fp8 {
                ops.gemv_fp8_rows(
                    stream,
                    &fp8.q.q,
                    &fp8.q.scale,
                    &self.conv_in,
                    &mut self.q,
                    DFLASH2_BLOCK,
                    q_dim,
                    h,
                )?;
                ops.gemv_fp8_rows(
                    stream,
                    &fp8.k.q,
                    &fp8.k.scale,
                    &self.conv_in,
                    &mut self.k,
                    DFLASH2_BLOCK,
                    kv_dim,
                    h,
                )?;
                ops.gemv_fp8_rows(
                    stream,
                    &fp8.v.q,
                    &fp8.v.scale,
                    &self.conv_in,
                    &mut self.v,
                    DFLASH2_BLOCK,
                    kv_dim,
                    h,
                )?;
            } else {
                let q_proj = lw.q_proj.as_ref().context("DFlash 2 q_proj missing")?;
                let x_in = self.conv_in.slice(..);
                let mut q_out = self.q.slice_mut(..);
                let mut k_out = self.k.slice_mut(..);
                let mut v_out = self.v.slice_mut(..);
                linear.gemm_bf16(
                    stream,
                    &mut [
                        Bf16Proj::new(q_proj, &x_in, &mut q_out),
                        Bf16Proj::new(&lw.k_proj, &x_in, &mut k_out),
                        Bf16Proj::new(&lw.v_proj, &x_in, &mut v_out),
                    ],
                    DFLASH2_BLOCK,
                )?;
            }

            // QK standard RMSNorm + NeoX RoPE + block K/V ring store
            ops.dflash2_rope_store(
                stream,
                Some(&mut self.q),
                &self.k,
                &self.v,
                Some(&lw.q_norm),
                &lw.k_norm,
                &self.inv_freq,
                &mut self.k_rings[l],
                &mut self.v_rings[l],
                &self.block_pos_dev,
                DFLASH2_BLOCK,
                q_heads,
                kv_heads,
                ring_slots,
                eps,
            )?;

            // Sliding-window GQA attention over ring
            ops.dflash2_attention(
                stream,
                &self.q,
                &self.k_rings[l],
                &self.v_rings[l],
                &mut self.attn,
                &self.block_pos_dev,
                DFLASH2_BLOCK,
                q_heads,
                kv_heads,
                w.sliding_window,
                ring_slots,
                self.causal_block,
            )?;

            // Output projection
            dflash2_proj(
                linear,
                ops,
                stream,
                lw.o_proj.as_ref(),
                lw.fp8.as_ref().map(|f| &f.o),
                &self.attn,
                &mut self.o,
                DFLASH2_BLOCK,
                h,
                q_dim,
            )?;

            // Attention output conv (side 1) + residual add + post_attention_layernorm
            ops.dflash2_conv_add_rms_norm(
                stream,
                &self.o,
                &self.conv_coef_attn,
                &lw.attention_conv.base_kernel,
                &mut self.residual,
                &lw.post_attention_layernorm,
                &mut self.h,
                DFLASH2_BLOCK,
                h,
                DFLASH2_CONV_GROUP,
                eps,
            )?;

            // MLP input conv (side 0)
            dflash2_proj(
                linear,
                ops,
                stream,
                lw.mlp_conv.kernel_projection.as_ref(),
                lw.mlp_conv.kernel_projection_fp8.as_ref(),
                &self.h,
                &mut self.conv_coef_mlp,
                DFLASH2_BLOCK,
                conv_coeffs,
                h,
            )?;
            ops.dflash2_conv(
                stream,
                &self.h,
                &self.conv_coef_mlp,
                0,
                &lw.mlp_conv.base_kernel,
                &mut self.conv_in,
                DFLASH2_BLOCK,
                h,
                DFLASH2_CONV_GROUP,
            )?;

            // MLP gate + up
            if let Some(fp8) = &lw.fp8 {
                ops.gemv_fp8_rows(
                    stream,
                    &fp8.gate.q,
                    &fp8.gate.scale,
                    &self.conv_in,
                    &mut self.gate,
                    DFLASH2_BLOCK,
                    inter,
                    h,
                )?;
                ops.gemv_fp8_rows(
                    stream,
                    &fp8.up.q,
                    &fp8.up.scale,
                    &self.conv_in,
                    &mut self.up,
                    DFLASH2_BLOCK,
                    inter,
                    h,
                )?;
            } else {
                let gate_proj = lw
                    .gate_proj
                    .as_ref()
                    .context("DFlash 2 gate_proj missing")?;
                let up_proj = lw.up_proj.as_ref().context("DFlash 2 up_proj missing")?;
                let x_in = self.conv_in.slice(..);
                let mut gate_out = self.gate.slice_mut(..);
                let mut up_out = self.up.slice_mut(..);
                linear.gemm_bf16(
                    stream,
                    &mut [
                        Bf16Proj::new(gate_proj, &x_in, &mut gate_out),
                        Bf16Proj::new(up_proj, &x_in, &mut up_out),
                    ],
                    DFLASH2_BLOCK,
                )?;
            }
            ops.swiglu(
                stream,
                &self.gate,
                &self.up,
                &mut self.act,
                DFLASH2_BLOCK * inter,
            )?;
            dflash2_proj(
                linear,
                ops,
                stream,
                lw.down_proj.as_ref(),
                lw.fp8.as_ref().map(|f| &f.down),
                &self.act,
                &mut self.mlp,
                DFLASH2_BLOCK,
                h,
                inter,
            )?;
        }

        // 3. Final layer MLP output conv (side 1) + residual add + final norm -> `y`.
        ops.dflash2_conv_add_rms_norm(
            stream,
            &self.mlp,
            &self.conv_coef_mlp,
            &w.layers[num_layers - 1].mlp_conv.base_kernel,
            &mut self.residual,
            &w.norm,
            &mut self.y,
            DFLASH2_BLOCK,
            h,
            DFLASH2_CONV_GROUP,
            eps,
        )?;

        // 4. Target LM head on block rows `1..1 + steps` -> top-16 candidates per step.
        let y_draft = self.y.slice(h..(steps + 1) * h);
        let mut logits_out = self.draft_logits.slice_mut(..steps * vocab);
        dflash2_proj(
            linear,
            ops,
            stream,
            lm_head,
            lm_head_fp8,
            &y_draft,
            &mut logits_out,
            steps,
            vocab,
            h,
        )?;
        self.draft_kernels.topk(
            stream,
            &self.draft_logits.slice(..steps * vocab),
            steps,
            vocab,
            vocab,
            None,
            None,
            &mut self.topk_scratch,
            &mut self.unary,
            &mut self.cand,
        )?;

        // 5. Selector hidden projection + greedy/coupled walk (`softcap = 0.0`).
        dflash2_proj(
            linear,
            ops,
            stream,
            w.selector_hidden_proj.as_ref(),
            w.selector_hidden_proj_fp8.as_ref(),
            &y_draft,
            &mut self.hp.slice_mut(..steps * DFLASH2_SELECTOR_RANK),
            steps,
            DFLASH2_SELECTOR_RANK,
            h,
        )?;
        self.draft_kernels.select(
            stream,
            &self.cand,
            &self.unary,
            &self.hp,
            w.selector_predecessor.slice(),
            w.selector_successor.slice(),
            &self.select_control,
            steps,
            0.0,
            &mut self.draft_ids,
            &mut self.confidence,
            None,
            &self.select_race,
        )?;
        Ok(())
    }
}
