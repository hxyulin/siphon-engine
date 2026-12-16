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

use std::{collections::HashSet, path::Path, sync::Arc};

use anyhow::{Context as _, ensure};
use cudarc::driver::{CudaSlice, CudaStream, CudaView, DevicePtr};
use half::bf16;
use safetensors::Dtype;
use serde_json::Value;
use siphon::{Checkpoint, Qwen4Config};

use crate::{
    Gpu,
    draft::rope_inv_freq_theta,
    gpu::{GraphCache, HostMapped, capture_graph},
    ops::{
        draft::{
            CONTROL, DEFAULT_DRAFT_TEMP_SCALE, DraftKernels, RACE_WORDS, TOP_K, TopkScratch,
            race_words_sampling,
        },
        linear_fp8::Fp8Rows,
        qwen4::Qwen4Ops,
        sample::Sampling,
    },
    qwen4::{
        model::{DenseLinear, DenseProj, MAX_QWEN4_VERIFY},
        weights::{HyperConnectionWeights, Qwen4DenseMatrix, Qwen4Fp8Matrix, Qwen4Nvfp4Matrix},
    },
};

/// Base L2-resident vocabulary rows kept in the compact DFlash 2 draft head
/// (~64 MiB in FP8, ~36 MiB in NVFP4).
const DFLASH2_BASE_VOCAB: usize = 32_768;

/// Maximum per-sequence supplementary rows (`id >= DFLASH2_BASE_VOCAB`) appended to the compact
/// draft head (special tokens + prompt/generated rare tokens).
const DFLASH2_SUPP_MAX: usize = 512;

/// Total rows allocated in the compact DFlash 2 draft head (`33,280` rows: ~65 MiB FP8,
/// ~36.7 MiB NVFP4).
const DFLASH2_COMPACT_CAP: usize = DFLASH2_BASE_VOCAB + DFLASH2_SUPP_MAX;

/// Qwen 4 special token ID range always seeded into the compact draft head supplement.
const QWEN4_SPECIAL_START: u32 = 248_044;
const QWEN4_SPECIAL_END: u32 = 248_078;

/// L2-resident compact FP8 or NVFP4 draft head (`32,768` base BPE tokens + up to `512` dynamic
/// special/context tokens). Only used during drafting; target verify always evaluates the full
/// exact vocabulary so target output distributions are 100% unchanged.
struct CompactDraftHead {
    head: Qwen4DenseMatrix,
    map_dev: CudaSlice<i32>,
    count_dev: CudaSlice<i32>,
    supp_set: HashSet<u32>,
    supp_len: usize,
    base_vocab: usize,
    cap: usize,
    vocab_size: usize,
}

impl CompactDraftHead {
    fn try_new(
        stream: &Arc<CudaStream>,
        lm_head: &Qwen4DenseMatrix,
        vocab_size: usize,
    ) -> anyhow::Result<Option<Self>> {
        let base_vocab = DFLASH2_BASE_VOCAB;
        let cap = DFLASH2_COMPACT_CAP;
        ensure!(
            lm_head.rows() >= vocab_size,
            "compact draft head lm_head.rows={} < vocab_size={vocab_size}",
            lm_head.rows()
        );
        let head = match lm_head {
            Qwen4DenseMatrix::Fp8(fp8_head) => {
                let k = fp8_head.k;
                let mut q = stream.alloc_zeros::<u8>(cap * k)?;
                let mut scale = stream.alloc_zeros::<f32>(cap)?;
                stream.memcpy_dtod(
                    &fp8_head.q.slice(..base_vocab * k),
                    &mut q.slice_mut(..base_vocab * k),
                )?;
                stream.memcpy_dtod(
                    &fp8_head.scale.slice(..base_vocab),
                    &mut scale.slice_mut(..base_vocab),
                )?;
                Qwen4DenseMatrix::Fp8(Qwen4Fp8Matrix {
                    q,
                    scale,
                    rows: cap,
                    k,
                })
            }
            Qwen4DenseMatrix::Int8(int8_head) => {
                let k = int8_head.k;
                let mut q = stream.alloc_zeros::<i8>(cap * k)?;
                let mut scale = stream.alloc_zeros::<f32>(cap)?;
                stream.memcpy_dtod(
                    &int8_head.q.slice(..base_vocab * k),
                    &mut q.slice_mut(..base_vocab * k),
                )?;
                stream.memcpy_dtod(
                    &int8_head.scale.slice(..base_vocab),
                    &mut scale.slice_mut(..base_vocab),
                )?;
                Qwen4DenseMatrix::Int8(super::weights::Qwen4Int8Matrix {
                    q,
                    scale,
                    rows: cap,
                    k,
                })
            }
            Qwen4DenseMatrix::Nvfp4(nv_head) => {
                let k = nv_head.k;
                ensure!(
                    k.is_multiple_of(16),
                    "NVFP4 compact draft head requires k % 16 == 0, got {k}"
                );
                let half_k = k / 2;
                let scale_k = k / 16;
                let mut w = stream.alloc_zeros::<u8>(cap * half_k)?;
                let mut s = stream.alloc_zeros::<u8>(cap * scale_k)?;
                let mut s2 = stream.alloc_zeros::<f32>(cap)?;
                stream.memcpy_dtod(
                    &nv_head.w.slice(..base_vocab * half_k),
                    &mut w.slice_mut(..base_vocab * half_k),
                )?;
                stream.memcpy_dtod(
                    &nv_head.s.slice(..base_vocab * scale_k),
                    &mut s.slice_mut(..base_vocab * scale_k),
                )?;
                stream.memcpy_dtod(
                    &nv_head.s2.slice(..base_vocab),
                    &mut s2.slice_mut(..base_vocab),
                )?;
                Qwen4DenseMatrix::Nvfp4(Box::new(Qwen4Nvfp4Matrix {
                    w,
                    s,
                    s2,
                    rows: cap,
                    k,
                }))
            }
            Qwen4DenseMatrix::Bf16 { .. } => return Ok(None),
        };
        let mut map_host = vec![0i32; cap];
        for (i, slot) in map_host.iter_mut().take(base_vocab).enumerate() {
            *slot = i32::try_from(i)?;
        }
        let map_dev = stream.clone_htod(&map_host)?;
        let count_dev = stream.clone_htod(&[i32::try_from(base_vocab)?])?;
        let mut me = Self {
            head,
            map_dev,
            count_dev,
            supp_set: HashSet::with_capacity(DFLASH2_SUPP_MAX),
            supp_len: 0,
            base_vocab,
            cap,
            vocab_size,
        };
        me.seed_specials(stream, lm_head)?;
        Ok(Some(me))
    }

    fn seed_specials(
        &mut self,
        stream: &Arc<CudaStream>,
        lm_head: &Qwen4DenseMatrix,
    ) -> anyhow::Result<()> {
        let end = QWEN4_SPECIAL_END.min(u32::try_from(self.vocab_size)?);
        let specials: Vec<u32> = (QWEN4_SPECIAL_START..end).collect();
        self.note_tokens(stream, lm_head, &specials)
    }

    fn reset(
        &mut self,
        stream: &Arc<CudaStream>,
        lm_head: &Qwen4DenseMatrix,
    ) -> anyhow::Result<()> {
        self.supp_set.clear();
        self.supp_len = 0;
        stream.memcpy_htod(&[i32::try_from(self.base_vocab)?], &mut self.count_dev)?;
        self.seed_specials(stream, lm_head)
    }

    fn note_tokens(
        &mut self,
        stream: &Arc<CudaStream>,
        lm_head: &Qwen4DenseMatrix,
        tokens: &[u32],
    ) -> anyhow::Result<()> {
        if self.supp_len >= DFLASH2_SUPP_MAX {
            return Ok(());
        }
        if !matches!(
            (&self.head, lm_head),
            (Qwen4DenseMatrix::Fp8(_), Qwen4DenseMatrix::Fp8(_))
                | (Qwen4DenseMatrix::Int8(_), Qwen4DenseMatrix::Int8(_))
                | (Qwen4DenseMatrix::Nvfp4(_), Qwen4DenseMatrix::Nvfp4(_))
        ) {
            return Ok(());
        }
        let base_u32 = u32::try_from(self.base_vocab)?;
        let vocab_u32 = u32::try_from(self.vocab_size)?;
        let mut added = false;
        for &tok in tokens {
            if tok < base_u32 || tok >= vocab_u32 {
                continue;
            }
            if self.supp_len >= DFLASH2_SUPP_MAX {
                break;
            }
            if !self.supp_set.insert(tok) {
                continue;
            }
            let row = self.base_vocab + self.supp_len;
            let src_row = tok as usize;
            match (&mut self.head, lm_head) {
                (Qwen4DenseMatrix::Fp8(dst), Qwen4DenseMatrix::Fp8(src)) => {
                    let k = dst.k;
                    stream.memcpy_dtod(
                        &src.q.slice(src_row * k..(src_row + 1) * k),
                        &mut dst.q.slice_mut(row * k..(row + 1) * k),
                    )?;
                    stream.memcpy_dtod(
                        &src.scale.slice(src_row..=src_row),
                        &mut dst.scale.slice_mut(row..=row),
                    )?;
                }
                (Qwen4DenseMatrix::Int8(dst), Qwen4DenseMatrix::Int8(src)) => {
                    let k = dst.k;
                    stream.memcpy_dtod(
                        &src.q.slice(src_row * k..(src_row + 1) * k),
                        &mut dst.q.slice_mut(row * k..(row + 1) * k),
                    )?;
                    stream.memcpy_dtod(
                        &src.scale.slice(src_row..=src_row),
                        &mut dst.scale.slice_mut(row..=row),
                    )?;
                }
                (Qwen4DenseMatrix::Nvfp4(dst), Qwen4DenseMatrix::Nvfp4(src)) => {
                    let half_k = dst.k / 2;
                    let scale_k = dst.k / 16;
                    stream.memcpy_dtod(
                        &src.w.slice(src_row * half_k..(src_row + 1) * half_k),
                        &mut dst.w.slice_mut(row * half_k..(row + 1) * half_k),
                    )?;
                    stream.memcpy_dtod(
                        &src.s.slice(src_row * scale_k..(src_row + 1) * scale_k),
                        &mut dst.s.slice_mut(row * scale_k..(row + 1) * scale_k),
                    )?;
                    stream.memcpy_dtod(
                        &src.s2.slice(src_row..=src_row),
                        &mut dst.s2.slice_mut(row..=row),
                    )?;
                }
                _ => unreachable!("checked matching compact head format above"),
            }
            let tok_i32 = i32::try_from(tok)?;
            stream.memcpy_htod(&[tok_i32], &mut self.map_dev.slice_mut(row..=row))?;
            self.supp_len += 1;
            added = true;
        }
        if added {
            let count = i32::try_from(self.base_vocab + self.supp_len)?;
            stream.memcpy_htod(&[count], &mut self.count_dev)?;
        }
        Ok(())
    }
}

/// Block size of Qwen 4 DFlash 2 (1 anchor row + 7 mask rows).
pub const DFLASH2_BLOCK: usize = 8;

/// Maximum speculative tokens drafted in one DFlash 2 block (`DFLASH2_BLOCK - 1`).
pub const MAX_QWEN4_DFLASH2_DRAFT: usize = DFLASH2_BLOCK - 1;

/// Default speculative tokens drafted per DFlash 2 round.
pub const DEFAULT_QWEN4_DFLASH2_DRAFT: usize = MAX_QWEN4_DFLASH2_DRAFT;

/// Expected hidden width of Qwen 4 DFlash 2 / DMTP drafters.
pub const DFLASH2_HIDDEN: usize = 2048;

/// Target hidden-state tap source expected by the drafter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dflash2FeatureSource {
    /// Mean-pooled 4-stream hyper-connection hidden state after each completed target layer
    /// (RadixArk `Qwen4-35B-A3B-Dflash2`).
    PostLayerHcMean,
    /// Single-stream mixed output of the next layer's `attn_hc.mix` (for `id < num_layers - 1`)
    /// or `final_hc.mix` (for `id == num_layers - 1`), used by `Piggy12/Qwen4-35B-A3B-dmtp`.
    PostNextHcMix,
}

/// Low-rank linear MTP T1 residual conditioner (`emb[1] += proj(down_proj(RMSNorm(h_mtp)))`).
#[derive(Debug)]
pub struct DmtpT1ConditionerWeights {
    /// Standard RMSNorm weight (`zero_centered_gamma = false`), BF16 `[hidden]`.
    pub norm: CudaSlice<bf16>,
    /// Down projection, `[rank, hidden]`.
    pub down_proj: Qwen4DenseMatrix,
    /// Up projection, `[hidden, rank]`.
    pub proj: Qwen4DenseMatrix,
    /// Bottleneck rank (`256`).
    pub rank: usize,
    /// RMSNorm epsilon (`1e-6`).
    pub eps: f32,
}

/// Channels sharing one dynamic convolution coefficient.
pub const DFLASH2_CONV_GROUP: usize = 16;

/// Taps per dynamic convolution (current row and previous row).
pub const DFLASH2_CONV_TAPS: usize = 2;

/// Selector codebook rank.
pub const DFLASH2_SELECTOR_RANK: usize = 256;

/// Candidates evaluated per draft step by the selector.
pub const DFLASH2_SELECTOR_TOP_K: usize = 16;

const _: () = assert!(DFLASH2_SELECTOR_TOP_K == TOP_K);

/// Grouped dynamic convolution weights wrapping a DFlash 2 / DMTP sublayer.
#[derive(Debug)]
pub struct Qwen4Dflash2ConvWeights {
    /// Base convolution kernel, BF16 `[2, 2, hidden]` (`[side, tap, channel]`).
    pub base_kernel: CudaSlice<bf16>,
    /// Coefficient projection, `[conv_coeffs, hidden]` (BF16 or per-row FP8).
    pub kernel_projection: Qwen4DenseMatrix,
}

/// One decoder layer of Qwen 4 DFlash 2 or DMTP.
#[derive(Debug)]
pub struct Qwen4Dflash2LayerWeights {
    /// Standard RMSNorm weight before attention, BF16 `[hidden]` (`None` when `attn_hc` is used).
    pub input_layernorm: Option<CudaSlice<bf16>>,
    /// Standard RMSNorm weight before MLP, BF16 `[hidden]` (`None` when `mlp_hc` is used).
    pub post_attention_layernorm: Option<CudaSlice<bf16>>,
    /// Optional 4-stream hyper-connection wrapping attention (DMTP).
    pub attn_hc: Option<HyperConnectionWeights>,
    /// Optional 4-stream hyper-connection wrapping MLP (DMTP).
    pub mlp_hc: Option<HyperConnectionWeights>,
    /// Dynamic convolution around attention.
    pub attention_conv: Qwen4Dflash2ConvWeights,
    /// Dynamic convolution around MLP.
    pub mlp_conv: Qwen4Dflash2ConvWeights,
    /// Query projection, `[q_dim, hidden]`.
    pub q_proj: Qwen4DenseMatrix,
    /// Optional sigmoid output gate projection, `[q_dim, hidden]` (DMTP).
    pub output_gate_proj: Option<Qwen4DenseMatrix>,
    /// Key projection, `[kv_dim, hidden]`.
    pub k_proj: Qwen4DenseMatrix,
    /// Value projection, `[kv_dim, hidden]`.
    pub v_proj: Qwen4DenseMatrix,
    /// Output projection, `[hidden, q_dim]`.
    pub o_proj: Qwen4DenseMatrix,
    /// Per-head RMSNorm for queries, BF16 `[head_dim]`.
    pub q_norm: CudaSlice<bf16>,
    /// Per-head RMSNorm for keys, BF16 `[head_dim]`.
    pub k_norm: CudaSlice<bf16>,
    /// MLP gate projection, `[inter, hidden]`.
    pub gate_proj: Qwen4DenseMatrix,
    /// MLP up projection, `[inter, hidden]`.
    pub up_proj: Qwen4DenseMatrix,
    /// MLP down projection, `[hidden, inter]`.
    pub down_proj: Qwen4DenseMatrix,
    /// Whether this layer uses full causal/context attention instead of sliding-window attention.
    pub is_full_attention: bool,
}

/// Loaded weights for `RadixArk/Qwen4-35B-A3B-Dflash2` or `Piggy12/Qwen4-35B-A3B-dmtp`.
#[derive(Debug)]
pub struct Qwen4Dflash2Weights {
    /// Target decoder layer indices tapped for draft context fusion.
    pub target_layer_ids: Vec<usize>,
    /// Which tensor each target layer tap captures.
    pub feature_source: Dflash2FeatureSource,
    /// Mask token ID filling unconditioned draft block positions.
    pub mask_token_id: usize,
    /// Vocabulary size (`248320`).
    pub vocab_size: usize,
    /// Hidden size (`2048`).
    pub hidden_size: usize,
    /// MLP intermediate width (`6144` for RadixArk DFlash 2, `512` for DMTP).
    pub intermediate_size: usize,
    /// Number of query heads (`16`).
    pub num_attention_heads: usize,
    /// Number of KV heads (`2`).
    pub num_key_value_heads: usize,
    /// Per-head dimension (`128` for RadixArk DFlash 2, `256` for DMTP).
    pub head_dim: usize,
    /// Attention sliding window (`2048` / `2049`).
    pub sliding_window: usize,
    /// RoPE base (`10_000_000.0`).
    pub rope_theta: f64,
    /// RMSNorm epsilon (`1e-6`).
    pub rms_norm_eps: f32,
    /// Whether the drafter was trained with causal within-block attention (`is_causal` in config).
    pub is_causal: bool,
    /// Whether `hidden_norm` uses Gemma `+1` zero-centered gamma (`true` for DMTP).
    pub hidden_norm_zero_centered: bool,
    /// Number of hyper-connection streams (`1` for standard DFlash 2, `4` for DMTP).
    pub hc_count: usize,
    /// Bottleneck rank of hyper-connection mixers (`0` when `hc_count == 1`, `256` for DMTP).
    pub hc_lowrank: usize,
    /// Optional symmetric output clamp after MLP output conv (`1000.0` for DMTP, `0.0` disabled).
    pub clip_mlp_output: f32,
    /// Context tap projection, `[hidden, num_taps * hidden]`.
    pub fc: Qwen4DenseMatrix,
    /// RMSNorm after `fc`, BF16 `[hidden]`.
    pub hidden_norm: CudaSlice<bf16>,
    /// Final standard RMSNorm of the draft decoder (`None` when `hc_mixer` is used).
    pub norm: Option<CudaSlice<bf16>>,
    /// Final 4-stream hyper-connection mixer (`Some` for DMTP).
    pub hc_mixer: Option<HyperConnectionWeights>,
    /// Optional DMTP low-rank T1 residual conditioner (`Some` for DMTP).
    pub dmtp: Option<DmtpT1ConditionerWeights>,
    /// Draft decoder layers (`len == 5`).
    pub layers: Vec<Qwen4Dflash2LayerWeights>,
    /// Selector hidden projection, `[256, hidden]`.
    pub selector_hidden_proj: Qwen4DenseMatrix,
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
            .unwrap_or(true);
        let use_hc = c
            .pointer("/dflash_config/use_hc")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let hc_count = if use_hc {
            json_usize_or(&c, "/dflash_config/hc_count", 4)?
        } else {
            1
        };
        let hc_lowrank = if use_hc {
            json_usize_or(&c, "/dflash_config/hc_lowrank", 256)?
        } else {
            0
        };
        let use_attn_output_gate = c
            .pointer("/dflash_config/use_attn_output_gate")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let hidden_norm_zero_centered = c
            .pointer("/dflash_config/zero_centered_gamma/hidden_norm")
            .and_then(Value::as_bool)
            .or_else(|| {
                c.pointer("/dflash_config/hidden_norm_zero_centered_gamma")
                    .and_then(Value::as_bool)
            })
            .unwrap_or(false);
        let clip_mlp_output = c
            .pointer("/dflash_config/clip_mlp_output")
            .and_then(Value::as_f64)
            .unwrap_or(0.0) as f32;
        let feature_source = match c
            .pointer("/dflash_config/feature_source")
            .or_else(|| c.pointer("/dflash_config/target_hidden_source"))
            .and_then(Value::as_str)
        {
            Some("post_layer_hc_mean") => Dflash2FeatureSource::PostLayerHcMean,
            _ => Dflash2FeatureSource::PostNextHcMix,
        };
        let is_dmtp = c
            .pointer("/dflash_config/mtp_t1_residual")
            .and_then(Value::as_bool)
            .unwrap_or(false)
            || c.pointer("/dflash_config/mtp_prefix")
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
            head_dim == 128 || head_dim == 256,
            "DFlash 2 / DMTP head_dim={head_dim}, expected 128 or 256"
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
        if !use_hc && let Some(gemma) = c.get("use_gemma_norm").and_then(Value::as_bool) {
            ensure!(
                !gemma,
                "Qwen 4 DFlash 2 expects standard RMSNorm (use_gemma_norm=false)"
            );
        }

        let layer_types: Vec<bool> = match c.get("layer_types").and_then(Value::as_array) {
            Some(arr) if arr.len() == num_layers => arr
                .iter()
                .map(|v| v.as_str() == Some("full_attention"))
                .collect(),
            _ => vec![false; num_layers],
        };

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
        let hc_h = hc_count * hidden_size;
        let conv_coeffs = 2 * DFLASH2_CONV_TAPS * (hidden_size / DFLASH2_CONV_GROUP);

        let load_hc = |prefix: &str, with_inject: bool| -> anyhow::Result<HyperConnectionWeights> {
            Ok(HyperConnectionWeights {
                hc_norm: loader.bf16(&format!("{prefix}.hc_norm.weight"), &[hc_h])?,
                input_mix_down: Qwen4DenseMatrix::bf16(
                    loader.bf16(
                        &format!("{prefix}.input_mix_weight_down.weight"),
                        &[hc_lowrank, hc_h],
                    )?,
                    hc_lowrank,
                    hc_h,
                ),
                input_mix_up: Qwen4DenseMatrix::bf16(
                    loader.bf16(
                        &format!("{prefix}.input_mix_weight_up.weight"),
                        &[hc_h, hc_lowrank],
                    )?,
                    hc_h,
                    hc_lowrank,
                ),
                block_inject: if with_inject {
                    Some(loader.bf16(
                        &format!("{prefix}.block_inject_weight.weight"),
                        &[hc_count, hc_h],
                    )?)
                } else {
                    None
                },
            })
        };

        let fc = Qwen4DenseMatrix::bf16(
            loader.bf16("fc.weight", &[hidden_size, num_taps * hidden_size])?,
            hidden_size,
            num_taps * hidden_size,
        );
        let hidden_norm = loader.bf16("hidden_norm.weight", &[hidden_size])?;
        let use_final_hc_mixer = use_hc
            && c.pointer("/dflash_config/use_final_hc_mixer")
                .and_then(Value::as_bool)
                .unwrap_or(false);
        let hc_mixer = if use_final_hc_mixer {
            Some(load_hc("hc_mixer", false)?)
        } else {
            None
        };
        let norm = if hc_mixer.is_some() {
            None
        } else {
            Some(loader.bf16("norm.weight", &[hidden_size])?)
        };

        let dmtp = if is_dmtp {
            let rank = json_usize_or(&c, "/dflash_config/mtp_t1_residual_rank", 256)?;
            let eps = c
                .pointer("/dflash_config/mtp_t1_residual_eps")
                .and_then(Value::as_f64)
                .unwrap_or(f64::from(rms_norm_eps)) as f32;
            Some(DmtpT1ConditionerWeights {
                norm: loader.bf16("mtp_prefix_conditioner.norm.weight", &[hidden_size])?,
                down_proj: Qwen4DenseMatrix::bf16(
                    loader.bf16(
                        "mtp_prefix_conditioner.down_proj.weight",
                        &[rank, hidden_size],
                    )?,
                    rank,
                    hidden_size,
                ),
                proj: Qwen4DenseMatrix::bf16(
                    loader.bf16("mtp_prefix_conditioner.proj.weight", &[hidden_size, rank])?,
                    hidden_size,
                    rank,
                ),
                rank,
                eps,
            })
        } else {
            None
        };

        let mut layers = Vec::with_capacity(num_layers);
        for (l, &is_full_attention) in layer_types.iter().enumerate() {
            let p = format!("layers.{l}.");
            let attn = format!("{p}self_attn.");
            let load_conv = |name: &str| -> anyhow::Result<Qwen4Dflash2ConvWeights> {
                Ok(Qwen4Dflash2ConvWeights {
                    base_kernel: loader.bf16(
                        &format!("{p}{name}.base_kernel"),
                        &[2, DFLASH2_CONV_TAPS, hidden_size],
                    )?,
                    kernel_projection: Qwen4DenseMatrix::bf16(
                        loader.bf16(
                            &format!("{p}{name}.kernel_projection.weight"),
                            &[conv_coeffs, hidden_size],
                        )?,
                        conv_coeffs,
                        hidden_size,
                    ),
                })
            };
            let (input_layernorm, post_attention_layernorm, attn_hc, mlp_hc) = if use_hc {
                (
                    None,
                    None,
                    Some(load_hc(&format!("layers.{l}.attn_hc"), true)?),
                    Some(load_hc(&format!("layers.{l}.mlp_hc"), true)?),
                )
            } else {
                (
                    Some(loader.bf16(&format!("{p}input_layernorm.weight"), &[hidden_size])?),
                    Some(loader.bf16(
                        &format!("{p}post_attention_layernorm.weight"),
                        &[hidden_size],
                    )?),
                    None,
                    None,
                )
            };
            let output_gate_proj = if use_attn_output_gate {
                Some(Qwen4DenseMatrix::bf16(
                    loader.bf16(
                        &format!("{attn}output_gate_proj.weight"),
                        &[q_dim, hidden_size],
                    )?,
                    q_dim,
                    hidden_size,
                ))
            } else {
                None
            };
            layers.push(Qwen4Dflash2LayerWeights {
                input_layernorm,
                post_attention_layernorm,
                attn_hc,
                mlp_hc,
                attention_conv: load_conv("attention_conv")?,
                mlp_conv: load_conv("mlp_conv")?,
                q_proj: Qwen4DenseMatrix::bf16(
                    loader.bf16(&format!("{attn}q_proj.weight"), &[q_dim, hidden_size])?,
                    q_dim,
                    hidden_size,
                ),
                output_gate_proj,
                k_proj: Qwen4DenseMatrix::bf16(
                    loader.bf16(&format!("{attn}k_proj.weight"), &[kv_dim, hidden_size])?,
                    kv_dim,
                    hidden_size,
                ),
                v_proj: Qwen4DenseMatrix::bf16(
                    loader.bf16(&format!("{attn}v_proj.weight"), &[kv_dim, hidden_size])?,
                    kv_dim,
                    hidden_size,
                ),
                o_proj: Qwen4DenseMatrix::bf16(
                    loader.bf16(&format!("{attn}o_proj.weight"), &[hidden_size, q_dim])?,
                    hidden_size,
                    q_dim,
                ),
                q_norm: loader.bf16(&format!("{attn}q_norm.weight"), &[head_dim])?,
                k_norm: loader.bf16(&format!("{attn}k_norm.weight"), &[head_dim])?,
                gate_proj: Qwen4DenseMatrix::bf16(
                    loader.bf16(
                        &format!("{p}mlp.gate_proj.weight"),
                        &[intermediate_size, hidden_size],
                    )?,
                    intermediate_size,
                    hidden_size,
                ),
                up_proj: Qwen4DenseMatrix::bf16(
                    loader.bf16(
                        &format!("{p}mlp.up_proj.weight"),
                        &[intermediate_size, hidden_size],
                    )?,
                    intermediate_size,
                    hidden_size,
                ),
                down_proj: Qwen4DenseMatrix::bf16(
                    loader.bf16(
                        &format!("{p}mlp.down_proj.weight"),
                        &[hidden_size, intermediate_size],
                    )?,
                    hidden_size,
                    intermediate_size,
                ),
                is_full_attention,
            });
        }

        let selector_hidden_proj = Qwen4DenseMatrix::bf16(
            loader.bf16(
                "candidate_selector.hidden_projection.weight",
                &[DFLASH2_SELECTOR_RANK, hidden_size],
            )?,
            DFLASH2_SELECTOR_RANK,
            hidden_size,
        );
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
            feature_source,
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
            hidden_norm_zero_centered,
            hc_count,
            hc_lowrank,
            clip_mlp_output,
            fc,
            hidden_norm,
            norm,
            hc_mixer,
            dmtp,
            layers,
            selector_hidden_proj,
            selector_predecessor,
            selector_successor,
        })
    }

    /// Quantizes all DFlash 2 / DMTP dense projections in-place to per-row FP8-E4M3 and drops
    /// their BF16 buffers immediately to save VRAM while running on `LinearRows` / `LinearFp8`.
    ///
    /// # Errors
    ///
    /// Returns an error if FP8 allocation or quantization fails.
    pub fn quantize_fp8_decode(
        &mut self,
        ops: &Qwen4Ops,
        stream: &Arc<CudaStream>,
    ) -> anyhow::Result<()> {
        let quant_hc = |hc: &mut HyperConnectionWeights| -> anyhow::Result<()> {
            hc.input_mix_down.quantize_in_place(ops, stream)?;
            hc.input_mix_up.quantize_in_place(ops, stream)?;
            Ok(())
        };
        self.fc.quantize_in_place(ops, stream)?;
        if let Some(hc) = &mut self.hc_mixer {
            quant_hc(hc)?;
        }
        if let Some(dmtp) = &mut self.dmtp {
            dmtp.down_proj.quantize_in_place(ops, stream)?;
            dmtp.proj.quantize_in_place(ops, stream)?;
        }
        for lw in &mut self.layers {
            if let Some(hc) = &mut lw.attn_hc {
                quant_hc(hc)?;
            }
            if let Some(hc) = &mut lw.mlp_hc {
                quant_hc(hc)?;
            }
            lw.attention_conv
                .kernel_projection
                .quantize_in_place(ops, stream)?;
            lw.mlp_conv
                .kernel_projection
                .quantize_in_place(ops, stream)?;
            lw.q_proj.quantize_in_place(ops, stream)?;
            if let Some(og) = &mut lw.output_gate_proj {
                og.quantize_in_place(ops, stream)?;
            }
            lw.k_proj.quantize_in_place(ops, stream)?;
            lw.v_proj.quantize_in_place(ops, stream)?;
            lw.o_proj.quantize_in_place(ops, stream)?;
            lw.gate_proj.quantize_in_place(ops, stream)?;
            lw.up_proj.quantize_in_place(ops, stream)?;
            lw.down_proj.quantize_in_place(ops, stream)?;
        }
        self.selector_hidden_proj.quantize_in_place(ops, stream)?;
        Ok(())
    }

    /// Whether dense weights have been quantized to per-row FP8.
    #[must_use]
    pub const fn has_fp8_dense(&self) -> bool {
        self.fc.is_fp8()
    }

    /// Whether this checkpoint is a DMTP drafter (native MTP proposes T1 + low-rank T1 residual).
    #[must_use]
    pub const fn is_dmtp(&self) -> bool {
        self.dmtp.is_some()
    }

    /// Whether any draft layer uses full attention (requiring full-prefix context commit).
    #[must_use]
    pub fn has_full_attention(&self) -> bool {
        self.layers.iter().any(|l| l.is_full_attention)
    }

    /// Ring slots for a given draft layer (`capacity + DFLASH2_BLOCK` for full-attention layers,
    /// `sliding_window + DFLASH2_BLOCK` for sliding-window layers).
    #[must_use]
    pub fn layer_ring_slots(&self, layer: usize, capacity: usize) -> usize {
        if self.layers[layer].is_full_attention {
            capacity + DFLASH2_BLOCK
        } else {
            self.sliding_window + DFLASH2_BLOCK
        }
    }

    /// Sliding window for a given draft layer (`0` for full attention, else `self.sliding_window`).
    #[must_use]
    pub fn layer_sliding_window(&self, layer: usize) -> usize {
        if self.layers[layer].is_full_attention {
            0
        } else {
            self.sliding_window
        }
    }

    /// Ring slots for sliding-window layers (`sliding_window + DFLASH2_BLOCK`).
    #[must_use]
    pub const fn ring_slots(&self) -> usize {
        self.sliding_window + DFLASH2_BLOCK
    }
}

/// Scratch buffers allocated only for DMTP / hyper-connection drafters (~650 KiB).
struct DmtpHcScratch {
    anchor_dev: CudaSlice<i32>,
    t1_tok_dev: CudaSlice<u32>,
    h_mtp_dev: CudaSlice<bf16>,
    t1_normed: CudaSlice<bf16>,
    t1_down: CudaSlice<bf16>,
    t1_delta: CudaSlice<bf16>,
    hyper: CudaSlice<bf16>,
    hyper_normed: CudaSlice<bf16>,
    hc_down_partials: CudaSlice<f32>,
    hc_down: CudaSlice<bf16>,
    hc_up: CudaSlice<bf16>,
    hc_inj_logits: CudaSlice<bf16>,
    hc_inj_w: CudaSlice<f32>,
    attn_gate: CudaSlice<bf16>,
    conv_out: CudaSlice<bf16>,
}

impl DmtpHcScratch {
    fn new(stream: &Arc<CudaStream>, w: &Qwen4Dflash2Weights) -> anyhow::Result<Self> {
        let h = w.hidden_size;
        let hc_h = w.hc_count * h;
        let lr = w.hc_lowrank;
        let q_dim = w.num_attention_heads * w.head_dim;
        let t1_rank = w.dmtp.as_ref().map_or(256, |d| d.rank);
        Ok(Self {
            anchor_dev: stream.alloc_zeros::<i32>(1)?,
            t1_tok_dev: stream.alloc_zeros::<u32>(1)?,
            h_mtp_dev: stream.alloc_zeros::<bf16>(h)?,
            t1_normed: stream.alloc_zeros::<bf16>(h)?,
            t1_down: stream.alloc_zeros::<bf16>(t1_rank)?,
            t1_delta: stream.alloc_zeros::<bf16>(h)?,
            hyper: stream.alloc_zeros::<bf16>(DFLASH2_BLOCK * hc_h)?,
            hyper_normed: stream.alloc_zeros::<bf16>(DFLASH2_BLOCK * hc_h)?,
            hc_down_partials: stream.alloc_zeros::<f32>(8 * DFLASH2_BLOCK * (lr + w.hc_count))?,
            hc_down: stream.alloc_zeros::<bf16>(DFLASH2_BLOCK * lr)?,
            hc_up: stream.alloc_zeros::<bf16>(DFLASH2_BLOCK * hc_h)?,
            hc_inj_logits: stream.alloc_zeros::<bf16>(DFLASH2_BLOCK * w.hc_count)?,
            hc_inj_w: stream.alloc_zeros::<f32>(DFLASH2_BLOCK * w.hc_count)?,
            attn_gate: stream.alloc_zeros::<bf16>(DFLASH2_BLOCK * q_dim)?,
            conv_out: stream.alloc_zeros::<bf16>(DFLASH2_BLOCK * h)?,
        })
    }
}

/// Device buffers, sliding/full KV caches, and captured CUDA graphs for Qwen 4 DFlash 2 / DMTP.
pub(crate) struct Qwen4Dflash2Runtime {
    pub(crate) weights: Qwen4Dflash2Weights,
    draft_kernels: DraftKernels,
    /// Model sequence capacity (used for full-attention DMTP layer ring sizing).
    capacity: usize,
    /// Precomputed RoPE frequencies `1 / theta^(2i/128)` (`[64]`, used when `head_dim == 128`).
    inv_freq: CudaSlice<f32>,
    /// Per-layer K caches, BF16 `[layer_ring_slots, kv_heads, head_dim]`.
    k_rings: Vec<CudaSlice<bf16>>,
    /// Per-layer V caches, BF16 `[layer_ring_slots, kv_heads, head_dim]`.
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
    /// Dedicated FP8 scratch for post-verify tap commit so it can run concurrently on `aux_stream`.
    commit_fp8_scratch: Fp8Rows,
    /// Captured post-verify tap commit graphs keyed on `(keep, on_aux_stream)`.
    commit_graphs: GraphCache<(usize, bool)>,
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
    dmtp_scratch: Option<DmtpHcScratch>,
    // Candidate selector scratch
    compact_head: Option<CompactDraftHead>,
    draft_logits: CudaSlice<bf16>,
    topk_scratch: TopkScratch,
    cand: CudaSlice<i32>,
    unary: CudaSlice<f32>,
    hp: CudaSlice<bf16>,
    draft_ids: CudaSlice<i32>,
    confidence: CudaSlice<f32>,
    /// Captured DFlash 2 / DMTP draft graphs keyed on `(steps, causal_block)`.
    draft_graphs: GraphCache<(usize, bool)>,
}

impl Qwen4Dflash2Runtime {
    pub(crate) fn new(
        gpu: &Gpu,
        weights: Qwen4Dflash2Weights,
        lm_head: &Qwen4DenseMatrix,
        capacity: usize,
        max_chunk: usize,
        causal_block: bool,
    ) -> anyhow::Result<Self> {
        let stream = gpu.stream();
        let draft_kernels = DraftKernels::load(gpu.context())?;

        let h = weights.hidden_size;
        let inter = weights.intermediate_size;
        let q_dim = weights.num_attention_heads * weights.head_dim;
        let kv_dim = weights.num_key_value_heads * weights.head_dim;
        let num_taps = weights.target_layer_ids.len();
        let conv_coeffs = 2 * DFLASH2_CONV_TAPS * (h / DFLASH2_CONV_GROUP);

        let inv_freq = stream.clone_htod(&rope_inv_freq_theta(weights.rope_theta))?;
        let mut k_rings = Vec::with_capacity(weights.layers.len());
        let mut v_rings = Vec::with_capacity(weights.layers.len());
        for l in 0..weights.layers.len() {
            let slots = weights.layer_ring_slots(l, capacity);
            k_rings.push(stream.alloc_zeros::<bf16>(slots * kv_dim)?);
            v_rings.push(stream.alloc_zeros::<bf16>(slots * kv_dim)?);
        }

        let dmtp_scratch = if weights.hc_count > 1 || weights.is_dmtp() {
            Some(DmtpHcScratch::new(stream, &weights)?)
        } else {
            None
        };

        let compact_head = if weights.vocab_size > DFLASH2_COMPACT_CAP && lm_head.k() == h {
            CompactDraftHead::try_new(stream, lm_head, weights.vocab_size)?
        } else {
            None
        };
        let logits_cols = match &compact_head {
            Some(ch) => ch.cap,
            None => weights.vocab_size,
        };

        let commit_cap = max_chunk.max(MAX_QWEN4_VERIFY);
        let commit_fp8_scratch = Fp8Rows::new(stream, MAX_QWEN4_VERIFY * num_taps * h)?;
        Ok(Self {
            prefill_taps: stream.alloc_zeros::<bf16>(commit_cap * num_taps * h)?,
            verify_taps: stream.alloc_zeros::<bf16>(MAX_QWEN4_VERIFY * num_taps * h)?,
            commit_pos_dev: stream.alloc_zeros::<i32>(1)?,
            commit_raw: stream.alloc_zeros::<bf16>(commit_cap * h)?,
            commit_normed: stream.alloc_zeros::<bf16>(commit_cap * h)?,
            commit_k: stream.alloc_zeros::<bf16>(commit_cap * kv_dim)?,
            commit_v: stream.alloc_zeros::<bf16>(commit_cap * kv_dim)?,
            commit_fp8_scratch,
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
            dmtp_scratch,
            compact_head,
            draft_logits: stream.alloc_zeros::<bf16>(MAX_QWEN4_DFLASH2_DRAFT * logits_cols)?,
            topk_scratch: TopkScratch::new(stream)?,
            cand: stream.alloc_zeros::<i32>(MAX_QWEN4_DFLASH2_DRAFT * TOP_K)?,
            unary: stream.alloc_zeros::<f32>(MAX_QWEN4_DFLASH2_DRAFT * TOP_K)?,
            hp: stream.alloc_zeros::<bf16>(MAX_QWEN4_DFLASH2_DRAFT * DFLASH2_SELECTOR_RANK)?,
            draft_ids: stream.alloc_zeros::<i32>(MAX_QWEN4_DFLASH2_DRAFT)?,
            confidence: stream.alloc_zeros::<f32>(MAX_QWEN4_DFLASH2_DRAFT)?,
            draft_graphs: GraphCache::default(),
            weights,
            draft_kernels,
            capacity,
            inv_freq,
            k_rings,
            v_rings,
            causal_block,
            temp_scale: DEFAULT_DRAFT_TEMP_SCALE,
        })
    }

    pub(crate) fn reset(
        &mut self,
        stream: &Arc<CudaStream>,
        lm_head: &Qwen4DenseMatrix,
    ) -> anyhow::Result<()> {
        stream.memset_zeros(&mut self.block_pos_dev)?;
        stream.memset_zeros(&mut self.commit_pos_dev)?;
        for ring in &mut self.k_rings {
            stream.memset_zeros(ring)?;
        }
        for ring in &mut self.v_rings {
            stream.memset_zeros(ring)?;
        }
        if let Some(ch) = &mut self.compact_head {
            ch.reset(stream, lm_head)?;
        }
        Ok(())
    }

    pub(crate) fn note_tokens(
        &mut self,
        stream: &Arc<CudaStream>,
        lm_head: &Qwen4DenseMatrix,
        tokens: &[u32],
    ) -> anyhow::Result<()> {
        if let Some(ch) = &mut self.compact_head {
            ch.note_tokens(stream, lm_head, tokens)?;
        }
        Ok(())
    }

    /// Appends raw device `(ptr, byte_len)` spans for all DFlash 2 sliding KV rings (~10 MiB total)
    /// so prefix snapshots can capture and restore DFlash 2 state at ~1.5 TB/s async DtoD.
    pub(crate) fn append_regions(&self, stream: &CudaStream, out: &mut Vec<(u64, usize)>) {
        for ring in &self.k_rings {
            out.push((
                ring.device_ptr(stream).0,
                ring.len() * std::mem::size_of::<bf16>(),
            ));
        }
        for ring in &self.v_rings {
            out.push((
                ring.device_ptr(stream).0,
                ring.len() * std::mem::size_of::<bf16>(),
            ));
        }
    }

    /// Rebuilds the prompt-dependent compact draft head supplement table from restored `raw_tokens`.
    pub(crate) fn restore_compact_head(
        &mut self,
        stream: &Arc<CudaStream>,
        lm_head: &Qwen4DenseMatrix,
        raw_tokens: &[u32],
    ) -> anyhow::Result<()> {
        if let Some(ch) = &mut self.compact_head {
            ch.reset(stream, lm_head)?;
            ch.note_tokens(stream, lm_head, raw_tokens)?;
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
    #[expect(
        clippy::too_many_arguments,
        reason = "takes prefill tap range and shared FP8 GEMM scratch"
    )]
    pub(crate) fn commit_prefill_taps(
        &mut self,
        stream: &Arc<CudaStream>,
        linear: &DenseLinear,
        ops: &Qwen4Ops,
        fp8_scratch: &mut Fp8Rows,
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
            fp8_scratch,
            &self.weights,
            self.capacity,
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

    /// Pre-captures post-verify tap-commit CUDA graphs for `keep in 1..=max_keep` on `stream`
    /// (`on_aux = true` when capturing on `aux_stream`, `false` on the primary stream) without
    /// launching them or mutating device state.
    pub(crate) fn warmup_commit_graphs(
        &mut self,
        stream: &Arc<CudaStream>,
        linear: &DenseLinear,
        ops: &Qwen4Ops,
        max_keep: usize,
        on_aux: bool,
    ) -> anyhow::Result<()> {
        let hi = max_keep.min(MAX_QWEN4_VERIFY);
        if hi == 0 {
            return Ok(());
        }
        stream.synchronize()?;
        for keep in 1..=hi {
            self.ensure_commit_graph(stream, linear, ops, keep, on_aux)?;
        }
        Ok(())
    }

    fn ensure_commit_graph(
        &mut self,
        stream: &Arc<CudaStream>,
        linear: &DenseLinear,
        ops: &Qwen4Ops,
        keep: usize,
        on_aux: bool,
    ) -> anyhow::Result<()> {
        let gkey = (keep, on_aux);
        if !self.commit_graphs.contains_key(&gkey) {
            let label = format!("qwen4_dflash2_commit_k{keep}_a{}", usize::from(on_aux));
            let s = Arc::clone(stream);
            let row_elems = self.weights.target_layer_ids.len() * self.weights.hidden_size;
            let taps_view = self.verify_taps.slice(..keep * row_elems);
            let capacity = self.capacity;
            let graph = capture_graph(&s, &label, || {
                Self::commit_taps_body(
                    &s,
                    linear,
                    ops,
                    &mut self.commit_fp8_scratch,
                    &self.weights,
                    capacity,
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
            self.commit_graphs.insert(gkey, graph);
        }
        Ok(())
    }

    /// Commits `keep` (`1..=MAX_QWEN4_VERIFY`) verified target tap rows from `self.verify_taps`
    /// starting at global position `start_pos` using a captured CUDA graph.
    ///
    /// Uses `self.commit_fp8_scratch` (disjoint from the model's `fp8_scratch`) so this call
    /// can execute concurrently on `aux_stream` (`on_aux = true`) alongside MTP forward on the
    /// primary stream.
    pub(crate) fn commit_verify_taps(
        &mut self,
        stream: &Arc<CudaStream>,
        linear: &DenseLinear,
        ops: &Qwen4Ops,
        keep: usize,
        start_pos: usize,
        on_aux: bool,
    ) -> anyhow::Result<()> {
        ensure!(
            (1..=MAX_QWEN4_VERIFY).contains(&keep),
            "commit_verify_taps keep={keep} out of range 1..={MAX_QWEN4_VERIFY}"
        );
        let pos_i32 = i32::try_from(start_pos)?;
        stream.memcpy_htod(&[pos_i32], &mut self.commit_pos_dev)?;
        self.ensure_commit_graph(stream, linear, ops, keep, on_aux)?;
        self.commit_graphs.launch(&(keep, on_aux))
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "takes disjoint field borrows so capture_graph can own self cleanly"
    )]
    fn commit_taps_body(
        stream: &Arc<CudaStream>,
        linear: &DenseLinear,
        ops: &Qwen4Ops,
        fp8_scratch: &mut Fp8Rows,
        weights: &Qwen4Dflash2Weights,
        capacity: usize,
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
        let kv_dim = weights.num_key_value_heads * weights.head_dim;
        let eps = weights.rms_norm_eps;
        let rope_theta = weights.rope_theta as f32;

        {
            let mut raw_out = commit_raw.slice_mut(..rows * h);
            linear.run(
                stream,
                ops,
                &mut [DenseProj::new(&weights.fc, taps, &mut raw_out)],
                rows,
                fp8_scratch,
            )?;
        }
        if weights.hidden_norm_zero_centered {
            ops.rms_norm_1p(
                stream,
                &commit_raw.slice(..rows * h),
                &weights.hidden_norm,
                &mut commit_normed.slice_mut(..rows * h),
                rows,
                h,
                eps,
            )?;
        } else {
            ops.dflash2_rms_norm(
                stream,
                &commit_raw.slice(..rows * h),
                &weights.hidden_norm,
                &mut commit_normed.slice_mut(..rows * h),
                rows,
                h,
                eps,
            )?;
        }

        let normed = commit_normed.slice(..rows * h);
        for (l, lw) in weights.layers.iter().enumerate() {
            {
                let mut k_out = commit_k.slice_mut(..rows * kv_dim);
                let mut v_out = commit_v.slice_mut(..rows * kv_dim);
                linear.run(
                    stream,
                    ops,
                    &mut [
                        DenseProj::new(&lw.k_proj, &normed, &mut k_out),
                        DenseProj::new(&lw.v_proj, &normed, &mut v_out),
                    ],
                    rows,
                    fp8_scratch,
                )?;
            }
            let ring_slots = weights.layer_ring_slots(l, capacity);
            if weights.head_dim == 256 {
                ops.dflash2_rope_store_256(
                    stream,
                    None,
                    &commit_k.slice(..rows * kv_dim),
                    &commit_v.slice(..rows * kv_dim),
                    None,
                    &lw.k_norm,
                    &mut k_rings[l],
                    &mut v_rings[l],
                    commit_pos_dev,
                    rows,
                    0,
                    weights.num_key_value_heads,
                    ring_slots,
                    eps,
                    rope_theta,
                )?;
            } else {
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
        }
        Ok(())
    }

    /// Launches one captured DFlash 2 block draft anchored at `(anchor_pos, root_token)` onto
    /// `stream` without host synchronization. Drafted token IDs (`i32`) are written to
    /// [`Self::draft_ids`].
    #[expect(
        clippy::too_many_arguments,
        reason = "takes target shared embed and lm_head without coupling runtime to Qwen4Weights"
    )]
    pub(crate) fn draft_round_async(
        &mut self,
        stream: &Arc<CudaStream>,
        linear: &DenseLinear,
        ops: &Qwen4Ops,
        fp8_scratch: &mut Fp8Rows,
        embed: &HostMapped<bf16>,
        lm_head: &Qwen4DenseMatrix,
        anchor_pos: usize,
        root_token: u32,
        steps: usize,
        sampling: Sampling,
    ) -> anyhow::Result<()> {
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
                self.draft_forward(&s, linear, ops, fp8_scratch, embed, lm_head, steps)
            })
            .with_context(|| format!("capturing {label}"))?;
            self.draft_graphs.insert(key, graph);
        }
        self.draft_graphs.launch(&key)?;
        Ok(())
    }

    /// Launches one captured DMTP continuation block draft (`tail_steps` in `1..=6`) conditioned
    /// on `(anchor_pos, root_token)` and native MTP's `(t1_tok_dev, h_mtp_dev)` without host sync.
    /// Drafted continuation token IDs (`T2..T_{1+tail_steps}`) are written to [`Self::draft_ids`].
    #[expect(
        clippy::too_many_arguments,
        reason = "takes target shared embed, lm_head, and MTP T1 token/hidden device buffers"
    )]
    pub(crate) fn draft_dmtp_round_async(
        &mut self,
        stream: &Arc<CudaStream>,
        linear: &DenseLinear,
        ops: &Qwen4Ops,
        fp8_scratch: &mut Fp8Rows,
        embed: &HostMapped<bf16>,
        lm_head: &Qwen4DenseMatrix,
        anchor_pos: usize,
        root_token: u32,
        t1_tok_src: &CudaSlice<u32>,
        h_mtp_src: &CudaSlice<bf16>,
        tail_steps: usize,
        sampling: Sampling,
    ) -> anyhow::Result<()> {
        ensure!(
            self.weights.is_dmtp() && self.dmtp_scratch.is_some(),
            "draft_dmtp_round_async requires a DMTP checkpoint"
        );
        ensure!(
            (1..=DFLASH2_BLOCK - 2).contains(&tail_steps),
            "DMTP tail_steps={tail_steps} out of range 1..={}",
            DFLASH2_BLOCK - 2
        );
        let pos_i32 = i32::try_from(anchor_pos)?;
        let root_i32 = i32::try_from(root_token)?;
        // `draft_select`'s `step_race` hashes `control[0] + control_rows(control) + e + 1`.
        // For DMTP, tail step `e` (`T_{2+e}`) is verified at target row `1 + e` (`anchor_pos + 1 + e`),
        // so `control = [anchor_pos, 0, t1]` aligns both RNG position and T1 predecessor anchor.
        // `control[2]` is overwritten on GPU from `t1_tok_dev` inside `dmtp_block_input`.
        let control = [pos_i32, 0, 0];
        let race = race_words_sampling(sampling, self.temp_scale);
        stream.memcpy_htod(&[pos_i32], &mut self.block_pos_dev)?;
        stream.memcpy_htod(&control, &mut self.select_control)?;
        stream.memcpy_htod(&race, &mut self.select_race)?;
        {
            let ds = self.dmtp_scratch.as_mut().expect("checked is_some");
            stream.memcpy_htod(&[root_i32], &mut ds.anchor_dev)?;
            stream.memcpy_dtod(&t1_tok_src.slice(..1), &mut ds.t1_tok_dev)?;
            stream.memcpy_dtod(
                &h_mtp_src.slice(..self.weights.hidden_size),
                &mut ds.h_mtp_dev,
            )?;
        }

        let key = (tail_steps, self.causal_block);
        if !self.draft_graphs.contains_key(&key) {
            let label = format!("qwen4_dmtp_draft_t{tail_steps}_c{}", usize::from(key.1));
            let s = Arc::clone(stream);
            let graph = capture_graph(&s, &label, || {
                self.draft_dmtp_forward(&s, linear, ops, fp8_scratch, embed, lm_head, tail_steps)
            })
            .with_context(|| format!("capturing {label}"))?;
            self.draft_graphs.insert(key, graph);
        }
        self.draft_graphs.launch(&key)?;
        Ok(())
    }

    /// Device buffer holding the `i32` draft token IDs produced by [`Self::draft_round_async`]
    /// or [`Self::draft_dmtp_round_async`].
    #[must_use]
    pub(crate) const fn draft_ids(&self) -> &CudaSlice<i32> {
        &self.draft_ids
    }

    /// Device buffer holding per-step `f32` draft softmax confidences (`[MAX_QWEN4_DFLASH2_DRAFT]`).
    #[must_use]
    pub(crate) const fn confidence(&self) -> &CudaSlice<f32> {
        &self.confidence
    }

    /// Device buffer holding the DMTP `T1` token ID (`u32[1]`) staged for GPU packing/readback.
    #[must_use]
    pub(crate) fn dmtp_t1_dev(&self) -> Option<&CudaSlice<u32>> {
        self.dmtp_scratch.as_ref().map(|ds| &ds.t1_tok_dev)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "runs Qwen4-style 4-stream HC mix for DMTP draft layers"
    )]
    fn run_dmtp_hc(
        stream: &Arc<CudaStream>,
        linear: &DenseLinear,
        ops: &Qwen4Ops,
        fp8_scratch: &mut Fp8Rows,
        hc: &HyperConnectionWeights,
        ds: &mut DmtpHcScratch,
        mixed_out: &mut CudaSlice<bf16>,
        h: usize,
        hc_count: usize,
        lr: usize,
        eps: f32,
        skip_norm: bool,
    ) -> anyhow::Result<()> {
        let rows = DFLASH2_BLOCK;
        let hc_h = hc_count * h;
        if !skip_norm {
            ops.rms_norm_1p(
                stream,
                &ds.hyper,
                &hc.hc_norm,
                &mut ds.hyper_normed,
                rows * hc_count,
                h,
                eps,
            )?;
        }
        if let (Qwen4DenseMatrix::Fp8(down_fp8), Qwen4DenseMatrix::Fp8(up_fp8)) =
            (&hc.input_mix_down, &hc.input_mix_up)
            && h == 2048
            && hc_count == 4
            && lr == 256
        {
            let (inj_w, inj_out) = if let Some(inject) = &hc.block_inject {
                (Some(inject), Some(&mut ds.hc_inj_w))
            } else {
                (None, None)
            };
            return ops.hc_fp8_fused_rows(
                stream,
                &down_fp8.q,
                &down_fp8.scale,
                &up_fp8.q,
                &up_fp8.scale,
                inj_w,
                &ds.hyper_normed,
                &mut ds.hc_down_partials,
                &mut ds.hc_down,
                mixed_out,
                inj_out,
                rows,
            );
        }

        // Generic BF16/fallback HC path.
        {
            let hn = ds.hyper_normed.slice(..rows * hc_h);
            let mut down_v = ds.hc_down.slice_mut(..rows * lr);
            linear.run(
                stream,
                ops,
                &mut [DenseProj::new(&hc.input_mix_down, &hn, &mut down_v)],
                rows,
                fp8_scratch,
            )?;
        }
        if let Some(inject) = &hc.block_inject {
            ops.tiny_gemv_bf16_rows(
                stream,
                inject,
                &ds.hyper_normed,
                &mut ds.hc_inj_logits,
                rows,
                hc_count,
                hc_h,
            )?;
            ops.hc_silu_div(
                stream,
                &mut ds.hc_down,
                Some(&ds.hc_inj_logits),
                Some(&mut ds.hc_inj_w),
                rows,
                lr,
                hc_count,
            )?;
        } else {
            ops.hc_silu_div(stream, &mut ds.hc_down, None, None, rows, lr, hc_count)?;
        }
        {
            let down_in = ds.hc_down.slice(..rows * lr);
            let mut up_out = ds.hc_up.slice_mut(..rows * hc_h);
            linear.run(
                stream,
                ops,
                &mut [DenseProj::new(&hc.input_mix_up, &down_in, &mut up_out)],
                rows,
                fp8_scratch,
            )?;
        }
        ops.hc_mix(
            stream,
            &ds.hc_up,
            &ds.hyper_normed,
            mixed_out,
            rows,
            h,
            hc_count,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "keeps full 5-layer HC DMTP block + selector graph capture order explicit"
    )]
    fn draft_dmtp_forward(
        &mut self,
        stream: &Arc<CudaStream>,
        linear: &DenseLinear,
        ops: &Qwen4Ops,
        fp8_scratch: &mut Fp8Rows,
        embed: &HostMapped<bf16>,
        lm_head: &Qwen4DenseMatrix,
        tail_steps: usize,
    ) -> anyhow::Result<()> {
        let w = &self.weights;
        let h = w.hidden_size;
        let hc_count = w.hc_count;
        let lr = w.hc_lowrank;
        let inter = w.intermediate_size;
        let q_heads = w.num_attention_heads;
        let kv_heads = w.num_key_value_heads;
        let vocab = w.vocab_size;
        let eps = w.rms_norm_eps;
        let rope_theta = w.rope_theta as f32;
        let num_layers = w.layers.len();
        let dmtp_w = w.dmtp.as_ref().expect("DMTP conditioner weights");
        let ds = self.dmtp_scratch.as_mut().expect("DMTP scratch");

        // 1. Compute low-rank MTP T1 residual: `t1_delta = proj(down_proj(RMSNorm(h_mtp)))`.
        ops.dflash2_rms_norm(
            stream,
            &ds.h_mtp_dev,
            &dmtp_w.norm,
            &mut ds.t1_normed,
            1,
            h,
            dmtp_w.eps,
        )?;
        {
            let x_in = ds.t1_normed.slice(..h);
            let mut down_out = ds.t1_down.slice_mut(..dmtp_w.rank);
            linear.run(
                stream,
                ops,
                &mut [DenseProj::new(&dmtp_w.down_proj, &x_in, &mut down_out)],
                1,
                fp8_scratch,
            )?;
        }
        {
            let x_in = ds.t1_down.slice(..dmtp_w.rank);
            let mut delta_out = ds.t1_delta.slice_mut(..h);
            linear.run(
                stream,
                ops,
                &mut [DenseProj::new(&dmtp_w.proj, &x_in, &mut delta_out)],
                1,
                fp8_scratch,
            )?;
        }

        // 2. Dual-anchor block input `[8, 4, 2048]`: row 0 = A, row 1 = T1 + t1_delta, rows 2..8 = MASK.
        // Also writes `select_control[2] = *t1_tok_dev`.
        ops.dmtp_block_input(
            stream,
            &ds.anchor_dev,
            &ds.t1_tok_dev,
            &ds.t1_delta,
            embed.slice(),
            vocab,
            w.mask_token_id,
            &mut ds.hyper,
            &mut self.select_control,
            DFLASH2_BLOCK,
            h,
            hc_count,
        )?;

        // 3. 5 HC + DFlash2-conv transformer layers (layers 0..3 sliding window, layer 4 full attn).
        let mut hyper_normed_ready = false;
        for l in 0..num_layers {
            let lw = &w.layers[l];
            let attn_hc = lw.attn_hc.as_ref().expect("DMTP attn_hc");
            let mlp_hc = lw.mlp_hc.as_ref().expect("DMTP mlp_hc");

            Self::run_dmtp_hc(
                stream,
                linear,
                ops,
                fp8_scratch,
                attn_hc,
                ds,
                &mut self.h,
                h,
                hc_count,
                lr,
                eps,
                hyper_normed_ready,
            )?;

            // Attention input conv (side 0)
            {
                let x_in = self.h.slice(..);
                let mut coef_out = self.conv_coef_attn.slice_mut(..);
                linear.run(
                    stream,
                    ops,
                    &mut [DenseProj::new(
                        &lw.attention_conv.kernel_projection,
                        &x_in,
                        &mut coef_out,
                    )],
                    DFLASH2_BLOCK,
                    fp8_scratch,
                )?;
            }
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

            // Q, K, V, and output_gate projections (batched in one LinearRows launch!)
            {
                let x_in = self.conv_in.slice(..);
                let mut q_out = self.q.slice_mut(..);
                let mut k_out = self.k.slice_mut(..);
                let mut v_out = self.v.slice_mut(..);
                if let Some(og_proj) = &lw.output_gate_proj {
                    let mut gate_out = ds.attn_gate.slice_mut(..);
                    linear.run(
                        stream,
                        ops,
                        &mut [
                            DenseProj::new(&lw.q_proj, &x_in, &mut q_out),
                            DenseProj::new(og_proj, &x_in, &mut gate_out),
                            DenseProj::new(&lw.k_proj, &x_in, &mut k_out),
                            DenseProj::new(&lw.v_proj, &x_in, &mut v_out),
                        ],
                        DFLASH2_BLOCK,
                        fp8_scratch,
                    )?;
                } else {
                    linear.run(
                        stream,
                        ops,
                        &mut [
                            DenseProj::new(&lw.q_proj, &x_in, &mut q_out),
                            DenseProj::new(&lw.k_proj, &x_in, &mut k_out),
                            DenseProj::new(&lw.v_proj, &x_in, &mut v_out),
                        ],
                        DFLASH2_BLOCK,
                        fp8_scratch,
                    )?;
                }
            }

            let ring_slots = w.layer_ring_slots(l, self.capacity);
            let sliding_win = w.layer_sliding_window(l);
            ops.dflash2_rope_store_256(
                stream,
                Some(&mut self.q),
                &self.k,
                &self.v,
                Some(&lw.q_norm),
                &lw.k_norm,
                &mut self.k_rings[l],
                &mut self.v_rings[l],
                &self.block_pos_dev,
                DFLASH2_BLOCK,
                q_heads,
                kv_heads,
                ring_slots,
                eps,
                rope_theta,
            )?;

            ops.dflash2_attention_256_gated(
                stream,
                &self.q,
                lw.output_gate_proj.as_ref().map(|_| &ds.attn_gate),
                &self.k_rings[l],
                &self.v_rings[l],
                &mut self.attn,
                &self.block_pos_dev,
                DFLASH2_BLOCK,
                q_heads,
                kv_heads,
                sliding_win,
                ring_slots,
                self.causal_block,
            )?;

            // Output projection + output conv (side 1) + fused HC inject & next RMSNorm
            {
                let x_in = self.attn.slice(..);
                let mut o_out = self.o.slice_mut(..);
                linear.run(
                    stream,
                    ops,
                    &mut [DenseProj::new(&lw.o_proj, &x_in, &mut o_out)],
                    DFLASH2_BLOCK,
                    fp8_scratch,
                )?;
            }
            ops.dflash2_conv(
                stream,
                &self.o,
                &self.conv_coef_attn,
                1,
                &lw.attention_conv.base_kernel,
                &mut ds.conv_out,
                DFLASH2_BLOCK,
                h,
                DFLASH2_CONV_GROUP,
            )?;
            ops.hc_inject_rms_norm_1p(
                stream,
                &mut ds.hyper,
                &ds.conv_out,
                &ds.hc_inj_w,
                &mlp_hc.hc_norm,
                &mut ds.hyper_normed,
                DFLASH2_BLOCK,
                h,
                hc_count,
                eps,
            )?;

            // MLP HC mix + MLP input conv (side 0)
            Self::run_dmtp_hc(
                stream,
                linear,
                ops,
                fp8_scratch,
                mlp_hc,
                ds,
                &mut self.h,
                h,
                hc_count,
                lr,
                eps,
                true,
            )?;
            {
                let x_in = self.h.slice(..);
                let mut coef_out = self.conv_coef_mlp.slice_mut(..);
                linear.run(
                    stream,
                    ops,
                    &mut [DenseProj::new(
                        &lw.mlp_conv.kernel_projection,
                        &x_in,
                        &mut coef_out,
                    )],
                    DFLASH2_BLOCK,
                    fp8_scratch,
                )?;
            }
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

            // MLP gate + up -> SwiGLU -> down -> output conv (side 1) + optional clamp
            {
                let x_in = self.conv_in.slice(..);
                let mut gate_out = self.gate.slice_mut(..);
                let mut up_out = self.up.slice_mut(..);
                linear.run(
                    stream,
                    ops,
                    &mut [
                        DenseProj::new(&lw.gate_proj, &x_in, &mut gate_out),
                        DenseProj::new(&lw.up_proj, &x_in, &mut up_out),
                    ],
                    DFLASH2_BLOCK,
                    fp8_scratch,
                )?;
            }
            ops.swiglu(
                stream,
                &self.gate,
                &self.up,
                &mut self.act,
                DFLASH2_BLOCK * inter,
            )?;
            {
                let x_in = self.act.slice(..);
                let mut mlp_out = self.mlp.slice_mut(..);
                linear.run(
                    stream,
                    ops,
                    &mut [DenseProj::new(&lw.down_proj, &x_in, &mut mlp_out)],
                    DFLASH2_BLOCK,
                    fp8_scratch,
                )?;
            }
            ops.dflash2_conv_clamped(
                stream,
                &self.mlp,
                &self.conv_coef_mlp,
                1,
                &lw.mlp_conv.base_kernel,
                &mut ds.conv_out,
                DFLASH2_BLOCK,
                h,
                DFLASH2_CONV_GROUP,
                w.clip_mlp_output,
            )?;

            let next_norm = if l + 1 < num_layers {
                w.layers[l + 1].attn_hc.as_ref().map(|hc| &hc.hc_norm)
            } else {
                w.hc_mixer.as_ref().map(|hc| &hc.hc_norm)
            };
            if let Some(nn) = next_norm {
                ops.hc_inject_rms_norm_1p(
                    stream,
                    &mut ds.hyper,
                    &ds.conv_out,
                    &ds.hc_inj_w,
                    nn,
                    &mut ds.hyper_normed,
                    DFLASH2_BLOCK,
                    h,
                    hc_count,
                    eps,
                )?;
                hyper_normed_ready = true;
            } else {
                ops.hc_inject(
                    stream,
                    &mut ds.hyper,
                    &ds.conv_out,
                    &ds.hc_inj_w,
                    DFLASH2_BLOCK,
                    h,
                    hc_count,
                )?;
                hyper_normed_ready = false;
            }
        }

        // 4. Final HC mixer -> `y [8, 2048]`.
        let hc_mixer = w.hc_mixer.as_ref().expect("DMTP final hc_mixer");
        Self::run_dmtp_hc(
            stream,
            linear,
            ops,
            fp8_scratch,
            hc_mixer,
            ds,
            &mut self.y,
            h,
            hc_count,
            lr,
            eps,
            hyper_normed_ready,
        )?;

        // 5. Target LM head (or compact draft head) + selector on scored rows `1..=tail_steps`.
        let y_draft = self.y.slice(h..(tail_steps + 1) * h);
        let (active_head, head_cols) = match &self.compact_head {
            Some(ch) => (&ch.head, ch.cap),
            None => (lm_head, vocab),
        };
        {
            let mut logits_out = self.draft_logits.slice_mut(..tail_steps * head_cols);
            let mut hp_out = self.hp.slice_mut(..tail_steps * DFLASH2_SELECTOR_RANK);
            let same_format = active_head.is_fp8() == w.selector_hidden_proj.is_fp8()
                && active_head.is_nvfp4() == w.selector_hidden_proj.is_nvfp4();
            if same_format {
                linear.run(
                    stream,
                    ops,
                    &mut [
                        DenseProj::new(active_head, &y_draft, &mut logits_out),
                        DenseProj::new(&w.selector_hidden_proj, &y_draft, &mut hp_out),
                    ],
                    tail_steps,
                    fp8_scratch,
                )?;
            } else {
                linear.run(
                    stream,
                    ops,
                    &mut [DenseProj::new(active_head, &y_draft, &mut logits_out)],
                    tail_steps,
                    fp8_scratch,
                )?;
                linear.run(
                    stream,
                    ops,
                    &mut [DenseProj::new(
                        &w.selector_hidden_proj,
                        &y_draft,
                        &mut hp_out,
                    )],
                    tail_steps,
                    fp8_scratch,
                )?;
            }
        }
        let (topk_count, topk_map) = match &self.compact_head {
            Some(ch) => (Some(&ch.count_dev), Some(&ch.map_dev)),
            None => (None, None),
        };
        self.draft_kernels.topk(
            stream,
            &self.draft_logits.slice(..tail_steps * head_cols),
            tail_steps,
            head_cols,
            head_cols,
            topk_count,
            topk_map,
            &mut self.topk_scratch,
            &mut self.unary,
            &mut self.cand,
        )?;
        self.draft_kernels.select(
            stream,
            &self.cand,
            &self.unary,
            &self.hp,
            w.selector_predecessor.slice(),
            w.selector_successor.slice(),
            &self.select_control,
            tail_steps,
            0.0,
            &mut self.draft_ids,
            &mut self.confidence,
            None,
            &self.select_race,
        )?;
        Ok(())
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
        fp8_scratch: &mut Fp8Rows,
        embed: &HostMapped<bf16>,
        lm_head: &Qwen4DenseMatrix,
        steps: usize,
    ) -> anyhow::Result<()> {
        let w = &self.weights;
        let h = w.hidden_size;
        let inter = w.intermediate_size;
        let q_heads = w.num_attention_heads;
        let kv_heads = w.num_key_value_heads;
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
            w.layers[0]
                .input_layernorm
                .as_ref()
                .expect("standard DFlash 2 input_layernorm"),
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
                    w.layers[l]
                        .input_layernorm
                        .as_ref()
                        .expect("standard DFlash 2 input_layernorm"),
                    &mut self.h,
                    DFLASH2_BLOCK,
                    h,
                    DFLASH2_CONV_GROUP,
                    eps,
                )?;
            }

            let lw = &w.layers[l];

            // Attention input conv (side 0)
            {
                let x_in = self.h.slice(..);
                let mut coef_out = self.conv_coef_attn.slice_mut(..);
                linear.run(
                    stream,
                    ops,
                    &mut [DenseProj::new(
                        &lw.attention_conv.kernel_projection,
                        &x_in,
                        &mut coef_out,
                    )],
                    DFLASH2_BLOCK,
                    fp8_scratch,
                )?;
            }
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

            // Q, K, V projections (batched into 1 LinearRows launch for both BF16 and FP8)
            {
                let x_in = self.conv_in.slice(..);
                let mut q_out = self.q.slice_mut(..);
                let mut k_out = self.k.slice_mut(..);
                let mut v_out = self.v.slice_mut(..);
                linear.run(
                    stream,
                    ops,
                    &mut [
                        DenseProj::new(&lw.q_proj, &x_in, &mut q_out),
                        DenseProj::new(&lw.k_proj, &x_in, &mut k_out),
                        DenseProj::new(&lw.v_proj, &x_in, &mut v_out),
                    ],
                    DFLASH2_BLOCK,
                    fp8_scratch,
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
            {
                let x_in = self.attn.slice(..);
                let mut o_out = self.o.slice_mut(..);
                linear.run(
                    stream,
                    ops,
                    &mut [DenseProj::new(&lw.o_proj, &x_in, &mut o_out)],
                    DFLASH2_BLOCK,
                    fp8_scratch,
                )?;
            }

            // Attention output conv (side 1) + residual add + post_attention_layernorm
            ops.dflash2_conv_add_rms_norm(
                stream,
                &self.o,
                &self.conv_coef_attn,
                &lw.attention_conv.base_kernel,
                &mut self.residual,
                lw.post_attention_layernorm
                    .as_ref()
                    .expect("standard DFlash 2 post_attention_layernorm"),
                &mut self.h,
                DFLASH2_BLOCK,
                h,
                DFLASH2_CONV_GROUP,
                eps,
            )?;

            // MLP input conv (side 0)
            {
                let x_in = self.h.slice(..);
                let mut coef_out = self.conv_coef_mlp.slice_mut(..);
                linear.run(
                    stream,
                    ops,
                    &mut [DenseProj::new(
                        &lw.mlp_conv.kernel_projection,
                        &x_in,
                        &mut coef_out,
                    )],
                    DFLASH2_BLOCK,
                    fp8_scratch,
                )?;
            }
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

            // MLP gate + up (batched into 1 LinearRows launch for both BF16 and FP8)
            {
                let x_in = self.conv_in.slice(..);
                let mut gate_out = self.gate.slice_mut(..);
                let mut up_out = self.up.slice_mut(..);
                linear.run(
                    stream,
                    ops,
                    &mut [
                        DenseProj::new(&lw.gate_proj, &x_in, &mut gate_out),
                        DenseProj::new(&lw.up_proj, &x_in, &mut up_out),
                    ],
                    DFLASH2_BLOCK,
                    fp8_scratch,
                )?;
            }
            ops.swiglu(
                stream,
                &self.gate,
                &self.up,
                &mut self.act,
                DFLASH2_BLOCK * inter,
            )?;
            {
                let x_in = self.act.slice(..);
                let mut mlp_out = self.mlp.slice_mut(..);
                linear.run(
                    stream,
                    ops,
                    &mut [DenseProj::new(&lw.down_proj, &x_in, &mut mlp_out)],
                    DFLASH2_BLOCK,
                    fp8_scratch,
                )?;
            }
        }

        // 3. Final layer MLP output conv (side 1) + residual add + final norm -> `y`.
        ops.dflash2_conv_add_rms_norm(
            stream,
            &self.mlp,
            &self.conv_coef_mlp,
            &w.layers[num_layers - 1].mlp_conv.base_kernel,
            &mut self.residual,
            w.norm.as_ref().expect("standard DFlash 2 final norm"),
            &mut self.y,
            DFLASH2_BLOCK,
            h,
            DFLASH2_CONV_GROUP,
            eps,
        )?;

        // 4. Target LM head (or L2-resident compact 32K + supplement draft head) + selector
        // hidden projection on block rows `1..1 + steps`.
        // Batch both when they share format (both BF16 or both FP8) to read `y_draft` once.
        let y_draft = self.y.slice(h..(steps + 1) * h);
        let (active_head, head_cols) = match &self.compact_head {
            Some(ch) => (&ch.head, ch.cap),
            None => (lm_head, vocab),
        };
        {
            let mut logits_out = self.draft_logits.slice_mut(..steps * head_cols);
            let mut hp_out = self.hp.slice_mut(..steps * DFLASH2_SELECTOR_RANK);
            let same_format = active_head.is_fp8() == w.selector_hidden_proj.is_fp8()
                && active_head.is_nvfp4() == w.selector_hidden_proj.is_nvfp4();
            if same_format {
                linear.run(
                    stream,
                    ops,
                    &mut [
                        DenseProj::new(active_head, &y_draft, &mut logits_out),
                        DenseProj::new(&w.selector_hidden_proj, &y_draft, &mut hp_out),
                    ],
                    steps,
                    fp8_scratch,
                )?;
            } else {
                linear.run(
                    stream,
                    ops,
                    &mut [DenseProj::new(active_head, &y_draft, &mut logits_out)],
                    steps,
                    fp8_scratch,
                )?;
                linear.run(
                    stream,
                    ops,
                    &mut [DenseProj::new(
                        &w.selector_hidden_proj,
                        &y_draft,
                        &mut hp_out,
                    )],
                    steps,
                    fp8_scratch,
                )?;
            }
        }
        let (topk_count, topk_map) = match &self.compact_head {
            Some(ch) => (Some(&ch.count_dev), Some(&ch.map_dev)),
            None => (None, None),
        };
        self.draft_kernels.topk(
            stream,
            &self.draft_logits.slice(..steps * head_cols),
            steps,
            head_cols,
            head_cols,
            topk_count,
            topk_map,
            &mut self.topk_scratch,
            &mut self.unary,
            &mut self.cand,
        )?;

        // 5. Selector greedy/coupled walk (`softcap = 0.0`).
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
