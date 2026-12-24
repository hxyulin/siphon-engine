//! Fast, sharded checkpoint packer for Mistral 5 (`NemoChonk`) producing ready-to-serve
//! Hugging Face directories (`*.safetensors` + `model.safetensors.index.json` + `siphon_quant.json`).
//!
//! Supported recipes:
//! - **`5090-maxq` (`Siphon-5090`)**: `INT8` dense/head + `W1`-asymmetric `MXFP4 / AbsVQ-4D-256 / AbsVQ-8D-16`
//!   contiguous per-layer MoE slabs (`g256`, `~29.4 GiB` w/ MTP -> fits 32 GB RTX 5090 + 256K–512K NVFP4 KV).
//! - **`5090-1m`**: `INT8` dense/head + `W1`-asymmetric `2×MXFP4 / 10×AbsVQ-4D-256 / 16×AbsVQ-8D-256` + `AbsVQ-8D-16` W2
//!   (`~27.1 GiB` w/ MTP -> fits 32 GB RTX 5090 + 1M NVFP4 KV).
//! - **`24g`**: `INT8` dense/head + `2×AbsVQ-4D-256 / 20×AbsVQ-8D-256 / 6×AbsVQ-8D-16` + `AbsVQ-8D-16` W2 (`~23.6 GiB`).
//! - **`nvfp4`**: Lossless `MXFP4 -> NVFP4` repack (`99.365%` bit-exact / `132.8 dB` SQNR, standard per-expert
//!   `F8_E4M3` `weight_scale` + `F32` `weight_scale_2`, exact native BF16 dense/head/embeddings).

use std::{
    collections::{BTreeMap, HashMap},
    fs::{self, File},
    io::{BufWriter, Write as _},
    path::Path,
    time::Instant,
};

use anyhow::{Context as _, Result, bail, ensure};
use safetensors::Dtype;
use serde::Serialize;
use siphon::{Checkpoint, Mistral5Config, Mistral5FfnType, canonicalize_weight_name};

use siphon_runtime::absvq::{
    ABSVQ_LDLQ_DAMP, ABSVQ_W1_SIGMA_DAMP, ABSVQ_W2_GH_DAMP, BlockMoeQuantSpec, LatentCovCalib,
    Mistral5KvPrecision, Mistral5MoePrecision, MoeMatrixFormat, NEMO_EARLY_LDLQ_W2_BLOCKS,
    NEMO_GH_W2_BLOCKS, NEMO_GH_W2_BLOCKS_8D256, NEMO_GH_W2_BLOCKS_V3C, NEMO_LOW6_W1_BLOCKS,
    NEMO_V3_W1_8D256_BLOCKS, NEMO_V3C_W1_4D256_BLOCKS, NEMO_V3C_W2_4D256_BLOCKS,
    SiphonQuantManifest, compute_w1_row_norm4_from_mxfp4, quantize_bf16_slices_to_int8_host,
    quantize_mxfp4_slab, quantize_mxfp4_slab_to_absvq4d256_ldlq_full,
    quantize_mxfp4_slab_to_absvq8d16_ldlq, quantize_mxfp4_slab_to_absvq8d16_ldlq_shared,
    quantize_mxfp4_slab_to_absvq8d256_ldlq_diag, quantize_mxfp4_slab_to_absvq8d256_ldlq_full,
};

/// Maximum uncompressed tensor bytes per output `.safetensors` shard (~4.2 GiB < 5 GB HF limit).
const MAX_SHARD_BYTES: usize = 4_500_000_000;

/// Supported Mistral 5 packing recipes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PackRecipe {
    /// Breakthrough RTX 5090 MaxQ (`INT8` dense + `P4-g256` asymmetric `AbsVQ-4D-256 / AbsVQ-8D-16 / MXFP4`).
    Siphon5090MaxQ,
    /// RTX 5090 1M-context (`INT8` dense + `R1-g256` asymmetric MoE).
    Siphon5090_1M,
    /// 24 GB GPU (`INT8` dense + `S1-g256` asymmetric MoE).
    Siphon24G,
    /// Lossless `MXFP4 -> NVFP4` repack (exact native BF16 dense + standard per-expert `F8_E4M3` NVFP4).
    Nvfp4,
}

impl PackRecipe {
    /// Parses a CLI `--recipe` name.
    ///
    /// # Errors
    ///
    /// Returns an error if the recipe name is unknown.
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "5090-maxq" | "siphon-5090" | "maxq" => Ok(Self::Siphon5090MaxQ),
            "5090-1m" | "1m" => Ok(Self::Siphon5090_1M),
            "24g" | "24gb" => Ok(Self::Siphon24G),
            "nvfp4" => Ok(Self::Nvfp4),
            other => bail!(
                "unknown Mistral 5 pack recipe `{other}`; expected one of: 5090-maxq, 5090-1m, 24g, nvfp4"
            ),
        }
    }

    #[must_use]
    const fn recipe_id(self, has_lat_calib: bool) -> &'static str {
        match (self, has_lat_calib) {
            (Self::Siphon5090MaxQ, true) => "5090-maxq-v3-g256",
            (Self::Siphon5090MaxQ, false) => "5090-maxq-v2-g256",
            (Self::Siphon5090_1M, true) => "5090-1m-v3-g256",
            (Self::Siphon5090_1M, false) => "5090-1m-r1-g256",
            (Self::Siphon24G, true) => "24g-v3-g256",
            (Self::Siphon24G, false) => "24g-s1-g256",
            (Self::Nvfp4, _) => "nvfp4-lossless-repack",
        }
    }

    #[must_use]
    const fn moe_precision(self) -> Mistral5MoePrecision {
        match self {
            Self::Siphon5090MaxQ => Mistral5MoePrecision::Asym5090MaxQ,
            Self::Siphon5090_1M => Mistral5MoePrecision::Asym5090_1M,
            Self::Siphon24G => Mistral5MoePrecision::Asym24G,
            Self::Nvfp4 => Mistral5MoePrecision::Nvfp4,
        }
    }

    #[must_use]
    const fn quantize_dense_int8(self) -> bool {
        !matches!(self, Self::Nvfp4)
    }

    #[must_use]
    const fn default_kv_precision(self) -> Mistral5KvPrecision {
        match self {
            Self::Nvfp4 => Mistral5KvPrecision::Bf16,
            Self::Siphon5090MaxQ | Self::Siphon5090_1M | Self::Siphon24G => {
                Mistral5KvPrecision::Nvfp4
            }
        }
    }

    #[must_use]
    const fn contiguous_moe_slabs(self) -> bool {
        !matches!(self, Self::Nvfp4)
    }
}

/// Summary statistics returned by [`pack_mistral5_checkpoint`].
#[derive(Debug, Clone)]
pub struct PackSummary {
    pub recipe: String,
    pub num_shards: usize,
    pub num_tensors: usize,
    pub total_weight_bytes: u64,
    pub elapsed_secs: f64,
}

struct PendingTensor {
    name: String,
    dtype: &'static str,
    shape: Vec<usize>,
    data: Vec<u8>,
}

#[derive(Serialize)]
struct HeaderEntry<'a> {
    dtype: &'a str,
    shape: &'a [usize],
    data_offsets: [usize; 2],
}

#[derive(Serialize)]
struct IndexFile {
    metadata: IndexMetadata,
    weight_map: BTreeMap<String, String>,
}

#[derive(Serialize)]
struct IndexMetadata {
    total_size: u64,
}

struct ShardWriter {
    dst_dir: std::path::PathBuf,
    pending: Vec<PendingTensor>,
    pending_bytes: usize,
    written_shards: Vec<(String, Vec<String>)>,
    total_weight_bytes: u64,
    total_tensors: usize,
}

impl ShardWriter {
    fn new(dst_dir: &Path) -> Result<Self> {
        fs::create_dir_all(dst_dir)
            .with_context(|| format!("creating output directory {}", dst_dir.display()))?;
        Ok(Self {
            dst_dir: dst_dir.to_path_buf(),
            pending: Vec::new(),
            pending_bytes: 0,
            written_shards: Vec::new(),
            total_weight_bytes: 0,
            total_tensors: 0,
        })
    }

    fn push(
        &mut self,
        name: String,
        dtype: &'static str,
        shape: Vec<usize>,
        data: Vec<u8>,
    ) -> Result<()> {
        if !self.pending.is_empty() && self.pending_bytes + data.len() > MAX_SHARD_BYTES {
            self.flush_shard()?;
        }
        self.pending_bytes += data.len();
        self.pending.push(PendingTensor {
            name,
            dtype,
            shape,
            data,
        });
        Ok(())
    }

    fn flush_shard(&mut self) -> Result<()> {
        if self.pending.is_empty() {
            return Ok(());
        }
        let shard_idx = self.written_shards.len() + 1;
        let tmp_name = format!("shard-{shard_idx:05}.tmp.safetensors");
        let tmp_path = self.dst_dir.join(&tmp_name);

        let mut header_map = serde_json::Map::new();
        let mut meta = serde_json::Map::new();
        meta.insert(
            "format".to_owned(),
            serde_json::Value::String("pt".to_owned()),
        );
        header_map.insert("__metadata__".to_owned(), serde_json::Value::Object(meta));

        let mut offset = 0usize;
        let mut names = Vec::with_capacity(self.pending.len());
        for t in &self.pending {
            let end = offset + t.data.len();
            let entry = HeaderEntry {
                dtype: t.dtype,
                shape: &t.shape,
                data_offsets: [offset, end],
            };
            header_map.insert(t.name.clone(), serde_json::to_value(entry)?);
            names.push(t.name.clone());
            offset = end;
        }
        let mut header_bytes = serde_json::to_vec(&serde_json::Value::Object(header_map))?;
        while header_bytes.len() % 8 != 0 {
            header_bytes.push(b' ');
        }

        let file = File::create(&tmp_path)
            .with_context(|| format!("creating shard {}", tmp_path.display()))?;
        let mut w = BufWriter::with_capacity(8 * 1024 * 1024, file);
        let hlen = u64::try_from(header_bytes.len())?;
        w.write_all(&hlen.to_le_bytes())?;
        w.write_all(&header_bytes)?;
        for t in &self.pending {
            w.write_all(&t.data)?;
        }
        w.flush()?;

        self.total_weight_bytes += u64::try_from(offset)?;
        self.total_tensors += self.pending.len();
        self.written_shards.push((tmp_name, names));
        self.pending.clear();
        self.pending_bytes = 0;
        Ok(())
    }

    fn finish(mut self) -> Result<(usize, usize, u64)> {
        self.flush_shard()?;
        let n = self.written_shards.len();
        let mut weight_map = BTreeMap::new();
        for (i, (tmp_name, names)) in self.written_shards.into_iter().enumerate() {
            let final_name = format!("model-{:05}-of-{n:05}.safetensors", i + 1);
            fs::rename(self.dst_dir.join(&tmp_name), self.dst_dir.join(&final_name))?;
            for name in names {
                weight_map.insert(name, final_name.clone());
            }
        }
        let index = IndexFile {
            metadata: IndexMetadata {
                total_size: self.total_weight_bytes,
            },
            weight_map,
        };
        let index_json = serde_json::to_string_pretty(&index)?;
        fs::write(
            self.dst_dir.join("model.safetensors.index.json"),
            index_json,
        )?;
        Ok((n, self.total_tensors, self.total_weight_bytes))
    }
}

fn dtype_str(dt: Dtype) -> Result<&'static str> {
    match dt {
        Dtype::BF16 => Ok("BF16"),
        Dtype::F16 => Ok("F16"),
        Dtype::F32 => Ok("F32"),
        Dtype::U8 => Ok("U8"),
        Dtype::I8 => Ok("I8"),
        Dtype::F8_E4M3 => Ok("F8_E4M3"),
        other => bail!("unsupported safetensors dtype {other:?} in Mistral 5 packer"),
    }
}

fn is_quantizable_dense_canon(canon: &str) -> bool {
    const SUFFIXES: &[&str] = &[
        ".self_attn.wq.weight",
        ".self_attn.wk.weight",
        ".self_attn.wv.weight",
        ".self_attn.wo_gate.weight",
        ".self_attn.o_proj.weight",
        ".self_attn.indexer.wq_b.weight",
        ".mlp.w1.weight",
        ".mlp.w2.weight",
        ".mlp.routed_expert_down_proj.weight",
        ".mlp.routed_expert_up_proj.weight",
        ".mlp.shared_experts.w1.weight",
        ".mlp.shared_experts.w2.weight",
        ".attention.wq.weight",
        ".attention.wk.weight",
        ".attention.wv.weight",
        ".attention.wo.weight",
        ".attention.indexer.wq_b.weight",
        ".routed_expert_down_proj.weight",
        ".routed_expert_up_proj.weight",
        ".shared_experts.w1.weight",
        ".shared_experts.w2.weight",
        ".feed_forward.w1.weight",
        ".feed_forward.w2.weight",
    ];
    canon == "lm_head.weight"
        || canon == "mtp_linear.weight"
        || SUFFIXES.iter().any(|s| canon.ends_with(s))
}

fn is_routed_expert_tensor(raw: &str) -> bool {
    raw.contains(".experts.")
}

#[cfg(target_os = "macos")]
pub(crate) mod metal_enc {
    use anyhow::Result;

    use siphon_runtime::{
        absvq::{
            ABSVQ_4D256_CB, ABSVQ_8D16_CB, ABSVQ_256_CB, MoeMatrixFormat,
            build_hadamard_ldlq_factors_256, quantize_mxfp4_slab,
        },
        metal::device::{MetalDevice, MetalLibrary, MetalPipeline},
    };

    const PACK_MSL: &str = r"
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

constant float E2M1_LUT[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
   -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
};

constant float GRID5[5] = { 0.88f, 0.94f, 1.00f, 1.06f, 1.12f };
constant float GRID9[9] = { 0.82f, 0.88f, 0.93f, 0.97f, 1.00f, 1.03f, 1.07f, 1.13f, 1.20f };

inline void fwht256_simd(thread float x[8], uint lane) {
    float a0 = x[0] + x[1], a1 = x[0] - x[1];
    float a2 = x[2] + x[3], a3 = x[2] - x[3];
    float a4 = x[4] + x[5], a5 = x[4] - x[5];
    float a6 = x[6] + x[7], a7 = x[6] - x[7];

    float b0 = a0 + a2, b1 = a1 + a3, b2 = a0 - a2, b3 = a1 - a3;
    float b4 = a4 + a6, b5 = a5 + a7, b6 = a4 - a6, b7 = a5 - a7;

    x[0] = b0 + b4; x[1] = b1 + b5; x[2] = b2 + b6; x[3] = b3 + b7;
    x[4] = b0 - b4; x[5] = b1 - b5; x[6] = b2 - b6; x[7] = b3 - b7;

    for (uint s = 1u; s < 32u; s <<= 1u) {
        bool hi = (lane & s) != 0u;
        for (uint i = 0u; i < 8u; ++i) {
            float v = x[i];
            float p = simd_shuffle_xor(v, s);
            x[i] = hi ? (p - v) : (v + p);
        }
    }
    for (uint i = 0u; i < 8u; ++i) {
        x[i] *= 0.0625f;
    }
}

struct PackParams {
    uint n_rows;
    uint k;
    uint group_shift;
    uint grid_mode;
    uint n_cd;
};

inline void load_mxfp4_chunk(
    device const uchar* q_row,
    device const uchar* s_row,
    uint c0,
    uint lane,
    thread float x[8]
) {
    uint blk32 = (c0 + lane * 8u) >> 5u;
    uchar se = s_row[blk32];
    float sc = (se == 0u) ? 0.0f : as_type<float>(uint(se) << 23u);
    uint qoff = (c0 + lane * 8u) >> 1u;
    uchar b0 = q_row[qoff + 0u];
    uchar b1 = q_row[qoff + 1u];
    uchar b2 = q_row[qoff + 2u];
    uchar b3 = q_row[qoff + 3u];
    x[0] = E2M1_LUT[b0 & 0xfu] * sc;
    x[1] = E2M1_LUT[b0 >> 4u] * sc;
    x[2] = E2M1_LUT[b1 & 0xfu] * sc;
    x[3] = E2M1_LUT[b1 >> 4u] * sc;
    x[4] = E2M1_LUT[b2 & 0xfu] * sc;
    x[5] = E2M1_LUT[b2 >> 4u] * sc;
    x[6] = E2M1_LUT[b3 & 0xfu] * sc;
    x[7] = E2M1_LUT[b3 >> 4u] * sc;
}

inline float group_sum(float v, uint group_shift) {
    if (group_shift == 8u) {
        return simd_sum(v);
    }
    // group_shift == 7 (128 elems = 16 lanes)
    v += simd_shuffle_xor(v, 1u);
    v += simd_shuffle_xor(v, 2u);
    v += simd_shuffle_xor(v, 4u);
    v += simd_shuffle_xor(v, 8u);
    return v;
}

inline float grid_mult(uint mode, uint idx) {
    if (mode == 9u) return GRID9[idx];
    if (mode == 5u) return GRID5[idx];
    return 1.0f;
}

kernel void pack_absvq4d256_slab(
    device const uchar* mxfp4_q [[buffer(0)]],
    device const uchar* mxfp4_s [[buffer(1)]],
    device const uchar* cb_u8   [[buffer(2)]],
    device uchar* out_q         [[buffer(3)]],
    device half* out_s          [[buffer(4)]],
    constant PackParams& p      [[buffer(5)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint sg                     [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    threadgroup float4 s_cb[256];
    threadgroup float s_hn2[256];
    for (uint i = tid; i < 256u; i += 128u) {
        uchar4 c = *(device const uchar4*)(cb_u8 + i * 4u);
        float4 cf = float4(c) * 0.015625f;
        s_cb[i] = cf;
        s_hn2[i] = 0.5f * dot(cf, cf);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint row = tgid * 4u + sg;
    if (row >= p.n_rows) return;
    uint n_chunks = p.k >> 8u;
    uint row_bytes = n_chunks * 96u;
    uint row_scales = p.k >> p.group_shift;
    float group_n = float(1u << p.group_shift);
    uint n_mults = (p.grid_mode == 9u) ? 9u : ((p.grid_mode == 5u) ? 5u : 1u);
    uint n_cd = p.n_cd;

    device const uchar* q_row = mxfp4_q + ulong(row) * ulong(p.k >> 1u);
    device const uchar* s_row = mxfp4_s + ulong(row) * ulong(p.k >> 5u);
    device uchar* dst_q = out_q + ulong(row) * ulong(row_bytes);
    device half* dst_s = out_s + ulong(row) * ulong(row_scales);

    for (uint ch = 0u; ch < n_chunks; ++ch) {
        uint c0 = ch << 8u;
        float x[8];
        load_mxfp4_chunk(q_row, s_row, c0, lane, x);
        fwht256_simd(x, lane);

        float sq = 0.0f;
        uint sgn = 0u;
        float ax[8];
        for (uint j = 0u; j < 8u; ++j) {
            if (x[j] < 0.0f) sgn |= (1u << j);
            ax[j] = fabs(x[j]);
            sq = fma(ax[j], ax[j], sq);
        }
        float rms = max(sqrt(group_sum(sq, p.group_shift) / group_n), 1e-8f);

        uint best0 = 0u, best1 = 0u;
        float best_s = rms;
        float best_err = 1e30f;

        for (uint mi = 0u; mi < n_mults; ++mi) {
            float s = rms * grid_mult(p.grid_mode, mi);
            uint cur0 = 0u, cur1 = 0u;
            for (uint cd = 0u; cd < n_cd; ++cd) {
                float inv_s = (s > 1e-12f) ? (1.0f / s) : 0.0f;
                float4 a0 = float4(ax[0], ax[1], ax[2], ax[3]) * inv_s;
                float4 a1 = float4(ax[4], ax[5], ax[6], ax[7]) * inv_s;
                float bs0 = -1e30f, bs1 = -1e30f;
                for (uint i = 0u; i < 256u; ++i) {
                    float4 cf = s_cb[i];
                    float hn2 = s_hn2[i];
                    float s0 = dot(cf, a0) - hn2;
                    float s1 = dot(cf, a1) - hn2;
                    if (s0 > bs0) { bs0 = s0; cur0 = i; }
                    if (s1 > bs1) { bs1 = s1; cur1 = i; }
                }
                float4 c0f = s_cb[cur0];
                float4 c1f = s_cb[cur1];
                float num = dot(float4(ax[0], ax[1], ax[2], ax[3]), c0f)
                          + dot(float4(ax[4], ax[5], ax[6], ax[7]), c1f);
                float den = dot(c0f, c0f) + dot(c1f, c1f);
                float g_num = group_sum(num, p.group_shift);
                float g_den = group_sum(den, p.group_shift);
                float opt_s = (g_den > 1e-12f) ? (g_num / g_den) : rms;
                s = float(half(opt_s));
            }
            if (n_mults == 1u) {
                best0 = cur0;
                best1 = cur1;
                best_s = s;
            } else {
                float4 c0f = s_cb[cur0] * s;
                float4 c1f = s_cb[cur1] * s;
                float4 d0 = float4(ax[0], ax[1], ax[2], ax[3]) - c0f;
                float4 d1 = float4(ax[4], ax[5], ax[6], ax[7]) - c1f;
                float err = group_sum(dot(d0, d0) + dot(d1, d1), p.group_shift);
                if (err < best_err) {
                    best_err = err;
                    best0 = cur0;
                    best1 = cur1;
                    best_s = s;
                }
            }
        }

        device uchar* ch_out = dst_q + ulong(ch) * 96ul;
        ch_out[lane * 2u] = uchar(best0);
        ch_out[lane * 2u + 1u] = uchar(best1);
        ch_out[64u + lane] = uchar(sgn);

        uint leader_mask = (p.group_shift == 8u) ? 31u : 15u;
        if ((lane & leader_mask) == 0u) {
            dst_s[(c0 + lane * 8u) >> p.group_shift] = half(best_s);
        }
    }
}

kernel void pack_absvq8d256_slab(
    device const uchar* mxfp4_q [[buffer(0)]],
    device const uchar* mxfp4_s [[buffer(1)]],
    device const uchar* cb_u8   [[buffer(2)]],
    device ushort* out_q        [[buffer(3)]],
    device half* out_s          [[buffer(4)]],
    constant PackParams& p      [[buffer(5)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint sg                     [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    threadgroup float4 s_cb0[256];
    threadgroup float4 s_cb1[256];
    threadgroup float s_hn2[256];
    for (uint i = tid; i < 256u; i += 128u) {
        uchar4 c0b = *(device const uchar4*)(cb_u8 + i * 8u);
        uchar4 c1b = *(device const uchar4*)(cb_u8 + i * 8u + 4u);
        float4 c0f = float4(c0b) * 0.015625f;
        float4 c1f = float4(c1b) * 0.015625f;
        s_cb0[i] = c0f;
        s_cb1[i] = c1f;
        s_hn2[i] = 0.5f * (dot(c0f, c0f) + dot(c1f, c1f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint row = tgid * 4u + sg;
    if (row >= p.n_rows) return;
    uint n_chunks = p.k >> 8u;
    uint row_codes = p.k >> 3u;
    uint row_scales = p.k >> p.group_shift;
    float group_n = float(1u << p.group_shift);
    uint n_mults = (p.grid_mode == 9u) ? 9u : ((p.grid_mode == 5u) ? 5u : 1u);
    uint n_cd = p.n_cd;

    device const uchar* q_row = mxfp4_q + ulong(row) * ulong(p.k >> 1u);
    device const uchar* s_row = mxfp4_s + ulong(row) * ulong(p.k >> 5u);
    device ushort* dst_q = out_q + ulong(row) * ulong(row_codes);
    device half* dst_s = out_s + ulong(row) * ulong(row_scales);

    for (uint ch = 0u; ch < n_chunks; ++ch) {
        uint c0 = ch << 8u;
        float x[8];
        load_mxfp4_chunk(q_row, s_row, c0, lane, x);
        fwht256_simd(x, lane);

        float sq = 0.0f;
        uint sgn = 0u;
        float ax[8];
        for (uint j = 0u; j < 8u; ++j) {
            if (x[j] < 0.0f) sgn |= (1u << j);
            ax[j] = fabs(x[j]);
            sq = fma(ax[j], ax[j], sq);
        }
        float rms = max(sqrt(group_sum(sq, p.group_shift) / group_n), 1e-8f);

        uint best = 0u;
        float best_s = rms;
        float best_err = 1e30f;

        for (uint mi = 0u; mi < n_mults; ++mi) {
            float s = rms * grid_mult(p.grid_mode, mi);
            uint cur = 0u;
            for (uint cd = 0u; cd < n_cd; ++cd) {
                float inv_s = (s > 1e-12f) ? (1.0f / s) : 0.0f;
                float4 a0 = float4(ax[0], ax[1], ax[2], ax[3]) * inv_s;
                float4 a1 = float4(ax[4], ax[5], ax[6], ax[7]) * inv_s;
                float bs = -1e30f;
                for (uint i = 0u; i < 256u; ++i) {
                    float sc = dot(s_cb0[i], a0) + dot(s_cb1[i], a1) - s_hn2[i];
                    if (sc > bs) { bs = sc; cur = i; }
                }
                float4 c0f = s_cb0[cur];
                float4 c1f = s_cb1[cur];
                float num = dot(float4(ax[0], ax[1], ax[2], ax[3]), c0f)
                          + dot(float4(ax[4], ax[5], ax[6], ax[7]), c1f);
                float den = dot(c0f, c0f) + dot(c1f, c1f);
                float g_num = group_sum(num, p.group_shift);
                float g_den = group_sum(den, p.group_shift);
                float opt_s = (g_den > 1e-12f) ? (g_num / g_den) : rms;
                s = float(half(opt_s));
            }
            if (n_mults == 1u) {
                best = cur;
                best_s = s;
            } else {
                float4 d0 = float4(ax[0], ax[1], ax[2], ax[3]) - s_cb0[cur] * s;
                float4 d1 = float4(ax[4], ax[5], ax[6], ax[7]) - s_cb1[cur] * s;
                float err = group_sum(dot(d0, d0) + dot(d1, d1), p.group_shift);
                if (err < best_err) {
                    best_err = err;
                    best = cur;
                    best_s = s;
                }
            }
        }

        dst_q[ch * 32u + lane] = ushort((best & 0xffu) | (sgn << 8u));
        uint leader_mask = (p.group_shift == 8u) ? 31u : 15u;
        if ((lane & leader_mask) == 0u) {
            dst_s[(c0 + lane * 8u) >> p.group_shift] = half(best_s);
        }
    }
}

kernel void pack_absvq8d16_slab(
    device const uchar* mxfp4_q [[buffer(0)]],
    device const uchar* mxfp4_s [[buffer(1)]],
    device const uchar* cb_u8   [[buffer(2)]],
    device uchar* out_q         [[buffer(3)]],
    device half* out_s          [[buffer(4)]],
    constant PackParams& p      [[buffer(5)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint sg                     [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    threadgroup float4 s_cb0[16];
    threadgroup float4 s_cb1[16];
    threadgroup float s_hn2[16];
    if (tid < 16u) {
        uchar4 c0b = *(device const uchar4*)(cb_u8 + tid * 8u);
        uchar4 c1b = *(device const uchar4*)(cb_u8 + tid * 8u + 4u);
        float4 c0f = float4(c0b) * 0.015625f;
        float4 c1f = float4(c1b) * 0.015625f;
        s_cb0[tid] = c0f;
        s_cb1[tid] = c1f;
        s_hn2[tid] = 0.5f * (dot(c0f, c0f) + dot(c1f, c1f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint row = tgid * 4u + sg;
    if (row >= p.n_rows) return;
    uint n_chunks = p.k >> 8u;
    uint row_bytes = n_chunks * 48u;
    uint row_scales = p.k >> p.group_shift;
    float group_n = float(1u << p.group_shift);
    uint n_mults = (p.grid_mode == 9u) ? 9u : ((p.grid_mode == 5u) ? 5u : 1u);
    uint n_cd = p.n_cd;

    device const uchar* q_row = mxfp4_q + ulong(row) * ulong(p.k >> 1u);
    device const uchar* s_row = mxfp4_s + ulong(row) * ulong(p.k >> 5u);
    device uchar* dst_q = out_q + ulong(row) * ulong(row_bytes);
    device half* dst_s = out_s + ulong(row) * ulong(row_scales);

    for (uint ch = 0u; ch < n_chunks; ++ch) {
        uint c0 = ch << 8u;
        float x[8];
        load_mxfp4_chunk(q_row, s_row, c0, lane, x);
        fwht256_simd(x, lane);

        float sq = 0.0f;
        uint sgn = 0u;
        float ax[8];
        for (uint j = 0u; j < 8u; ++j) {
            if (x[j] < 0.0f) sgn |= (1u << j);
            ax[j] = fabs(x[j]);
            sq = fma(ax[j], ax[j], sq);
        }
        float rms = max(sqrt(group_sum(sq, p.group_shift) / group_n), 1e-8f);

        uint best = 0u;
        float best_s = rms;
        float best_err = 1e30f;

        for (uint mi = 0u; mi < n_mults; ++mi) {
            float s = rms * grid_mult(p.grid_mode, mi);
            uint cur = 0u;
            for (uint cd = 0u; cd < n_cd; ++cd) {
                float inv_s = (s > 1e-12f) ? (1.0f / s) : 0.0f;
                float4 a0 = float4(ax[0], ax[1], ax[2], ax[3]) * inv_s;
                float4 a1 = float4(ax[4], ax[5], ax[6], ax[7]) * inv_s;
                float bs = -1e30f;
                for (uint i = 0u; i < 16u; ++i) {
                    float sc = dot(s_cb0[i], a0) + dot(s_cb1[i], a1) - s_hn2[i];
                    if (sc > bs) { bs = sc; cur = i; }
                }
                float4 c0f = s_cb0[cur];
                float4 c1f = s_cb1[cur];
                float num = dot(float4(ax[0], ax[1], ax[2], ax[3]), c0f)
                          + dot(float4(ax[4], ax[5], ax[6], ax[7]), c1f);
                float den = dot(c0f, c0f) + dot(c1f, c1f);
                float g_num = group_sum(num, p.group_shift);
                float g_den = group_sum(den, p.group_shift);
                float opt_s = (g_den > 1e-12f) ? (g_num / g_den) : rms;
                s = float(half(opt_s));
            }
            if (n_mults == 1u) {
                best = cur;
                best_s = s;
            } else {
                float4 d0 = float4(ax[0], ax[1], ax[2], ax[3]) - s_cb0[cur] * s;
                float4 d1 = float4(ax[4], ax[5], ax[6], ax[7]) - s_cb1[cur] * s;
                float err = group_sum(dot(d0, d0) + dot(d1, d1), p.group_shift);
                if (err < best_err) {
                    best_err = err;
                    best = cur;
                    best_s = s;
                }
            }
        }

        uint pair_idx = simd_shuffle_xor(best, 1u);
        device uchar* ch_out = dst_q + ulong(ch) * 48ul;
        if ((lane & 1u) == 0u) {
            ch_out[lane >> 1u] = uchar((best & 0xfu) | ((pair_idx & 0xfu) << 4u));
        }
        ch_out[16u + lane] = uchar(sgn);

        uint leader_mask = (p.group_shift == 8u) ? 31u : 15u;
        if ((lane & leader_mask) == 0u) {
            dst_s[(c0 + lane * 8u) >> p.group_shift] = half(best_s);
        }
    }
}

struct LdlqParams {
    uint n_exp;
    uint rows_per_exp;
    uint k;
    uint shared_l;
};

struct GhParams {
    uint n_rows;
    uint dim;
    float clamp_scale;
    float inv_clamp;
};

constant float GH16_U_MSL[16] = {
    -6.6308782f, -5.4722257f, -4.4929553f, -3.6008736f,
    -2.7602451f, -1.9519804f, -1.1638291f, -0.38676061f,
     0.38676061f, 1.1638291f,  1.9519804f,  2.7602451f,
     3.6008736f,  4.4929553f,  5.4722257f,  6.6308782f
};

constant float GH16_W_MSL[16] = {
    1.4978147e-10f, 1.3094732e-07f, 1.5300032e-05f, 5.2598493e-04f,
    7.2669376e-03f, 4.7284752e-02f, 1.5833837e-01f, 2.8656852e-01f,
    2.8656852e-01f, 1.5833837e-01f, 4.7284752e-02f, 7.2669376e-03f,
    5.2598493e-04f, 1.5300032e-05f, 1.3094732e-07f, 1.4978147e-10f
};

inline void load_mxfp4_tile32x32(
    device const uchar* mxfp4_q,
    device const uchar* mxfp4_s,
    uint row_base,
    uint col_tile,
    uint n_rows,
    uint dim,
    uint tid,
    threadgroup float dst[32][32]
) {
    uint lr = tid >> 2u;
    uint grp8 = (tid & 3u) << 3u;
    uint gr = row_base + lr;
    if (gr < n_rows) {
        device const uchar* q_row = mxfp4_q + ulong(gr) * ulong(dim >> 1u);
        device const uchar* s_row = mxfp4_s + ulong(gr) * ulong(dim >> 5u);
        uchar se = s_row[col_tile];
        float sc = (se == 0u) ? 0.0f : as_type<float>(uint(se) << 23u);
        uint qoff = ((col_tile << 5u) + grp8) >> 1u;
        uchar b0 = q_row[qoff + 0u];
        uchar b1 = q_row[qoff + 1u];
        uchar b2 = q_row[qoff + 2u];
        uchar b3 = q_row[qoff + 3u];
        dst[lr][grp8 + 0u] = E2M1_LUT[b0 & 0xfu] * sc;
        dst[lr][grp8 + 1u] = E2M1_LUT[b0 >> 4u] * sc;
        dst[lr][grp8 + 2u] = E2M1_LUT[b1 & 0xfu] * sc;
        dst[lr][grp8 + 3u] = E2M1_LUT[b1 >> 4u] * sc;
        dst[lr][grp8 + 4u] = E2M1_LUT[b2 & 0xfu] * sc;
        dst[lr][grp8 + 5u] = E2M1_LUT[b2 >> 4u] * sc;
        dst[lr][grp8 + 6u] = E2M1_LUT[b3 & 0xfu] * sc;
        dst[lr][grp8 + 7u] = E2M1_LUT[b3 >> 4u] * sc;
    } else {
        for (uint i = 0u; i < 8u; ++i) dst[lr][grp8 + i] = 0.0f;
    }
}

kernel void compute_w2_gh_sqrt_slab(
    device const uchar* w1_q [[buffer(0)]],
    device const uchar* w1_s [[buffer(1)]],
    device const float* mu   [[buffer(2)]],
    device const float* cov  [[buffer(3)]],
    device float* out_d      [[buffer(4)]],
    constant GhParams& p     [[buffer(5)]],
    uint tgid                [[threadgroup_position_in_grid]],
    uint tid                 [[thread_index_in_threadgroup]],
    uint sg                  [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float s_wk[32][32];
    threadgroup float s_cov[32][32];
    threadgroup float s_y[32][32];

    uint row_base = tgid * 32u;
    uint n_tiles = p.dim >> 5u;
    float mz_reg = 0.0f;
    float vz_reg = 0.0f;

    for (uint col_tile = 0u; col_tile < n_tiles; ++col_tile) {
        simdgroup_float8x8 acc[4];
        for (uint c = 0u; c < 4u; ++c) {
            acc[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

        for (uint k_tile = 0u; k_tile <= col_tile; ++k_tile) {
            load_mxfp4_tile32x32(w1_q, w1_s, row_base, k_tile, p.n_rows, p.dim, tid, s_wk);
            uint rc = tid >> 2u;
            uint cg = (tid & 3u) << 3u;
            float sym_scale = (k_tile < col_tile) ? 2.0f : 1.0f;
            device const float* cov_src = cov + ulong(k_tile * 32u + rc) * ulong(p.dim) + ulong(col_tile * 32u + cg);
            for (uint i = 0u; i < 8u; ++i) {
                s_cov[rc][cg + i] = cov_src[i] * sym_scale;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint ks = 0u; ks < 4u; ++ks) {
                simdgroup_float8x8 a;
                simdgroup_load(a, &s_wk[sg * 8u][ks * 8u], 32);
                for (uint cs = 0u; cs < 4u; ++cs) {
                    simdgroup_float8x8 b;
                    simdgroup_load(b, &s_cov[ks * 8u][cs * 8u], 32);
                    simdgroup_multiply_accumulate(acc[cs], a, b, acc[cs]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint cs = 0u; cs < 4u; ++cs) {
            simdgroup_store(acc[cs], &s_y[sg * 8u][cs * 8u], 32);
        }
        load_mxfp4_tile32x32(w1_q, w1_s, row_base, col_tile, p.n_rows, p.dim, tid, s_wk);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 32u) {
            uint cbase = col_tile * 32u;
            for (uint c = 0u; c < 32u; ++c) {
                float wv = s_wk[tid][c];
                mz_reg = fma(wv, mu[cbase + c], mz_reg);
                vz_reg = fma(wv, s_y[tid][c], vz_reg);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid < 32u && (row_base + tid) < p.n_rows) {
        float std_z = sqrt(max(vz_reg, 1e-12f));
        float e_x2 = 0.0f;
        for (uint k = 0u; k < 16u; ++k) {
            float z = fma(std_z, GH16_U_MSL[k], mz_reg);
            if (z > 0.0f) {
                float act = p.clamp_scale * tanh(min(z * z * p.inv_clamp, 20.0f));
                e_x2 = fma(GH16_W_MSL[k], act * act, e_x2);
            }
        }
        out_d[row_base + tid] = sqrt(max(e_x2, 1e-12f));
    }
}

kernel void pack_absvq4d256_ldlq_full_slab(
    device const uchar* mxfp4_q  [[buffer(0)]],
    device const uchar* mxfp4_s  [[buffer(1)]],
    device const uchar* cb_u8    [[buffer(2)]],
    device const float* l_full   [[buffer(3)]],
    device const float* inv_full [[buffer(4)]],
    device uchar* out_q          [[buffer(5)]],
    device half* out_s           [[buffer(6)]],
    constant LdlqParams& p       [[buffer(7)]],
    uint tgid                    [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint sg                      [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    threadgroup float4 s_cb[256];
    threadgroup float s_hn2[256];
    threadgroup float s_w[4][256];
    threadgroup float s_c[4][256];
    threadgroup float s_ej[4][4];
    threadgroup float s_wt[4][4];
    for (uint i = tid; i < 256u; i += 128u) {
        uchar4 c = *(device const uchar4*)(cb_u8 + i * 4u);
        float4 cf = float4(c) * 0.015625f;
        s_cb[i] = cf;
        s_hn2[i] = 0.5f * dot(cf, cf);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint row = tgid * 4u + sg;
    uint total_rows = p.n_exp * p.rows_per_exp;
    if (row >= total_rows) return;
    uint n_chunks = p.k >> 8u;

    device const uchar* q_row = mxfp4_q + ulong(row) * ulong(p.k >> 1u);
    device const uchar* s_row = mxfp4_s + ulong(row) * ulong(p.k >> 5u);

    // Cross-chunk residual accumulator in L-space for chunks 0..3 (supports k <= 1024).
    float r_cross[4][8];
    for (uint c = 0u; c < 4u; ++c) {
        for (uint k = 0u; k < 8u; ++k) r_cross[c][k] = 0.0f;
    }

    for (int ch_i = int(n_chunks) - 1; ch_i >= 0; --ch_i) {
        uint ch = uint(ch_i);
        uint b0 = ch << 8u;
        device const float* invL = inv_full + ulong(ch) * 1024ul;

        float w_rot[8];
        load_mxfp4_chunk(q_row, s_row, b0, lane, w_rot);
        fwht256_simd(w_rot, lane);

        float sq = 0.0f;
        for (uint k = 0u; k < 8u; ++k) {
            s_w[sg][lane * 8u + k] = w_rot[k];
            sq = fma(w_rot[k], w_rot[k], sq);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        float rms = max(sqrt(simd_sum(sq) / 256.0f), 1e-8f);

        float wl[8];
        for (uint k = 0u; k < 8u; ++k) {
            uint col = lane * 8u + k;
            float acc = 0.0f;
            for (uint r = col; r < 256u; ++r) {
                acc = fma(s_w[sg][r], l_full[(b0 + r) * p.k + (b0 + col)], acc);
            }
            wl[k] = acc - r_cross[ch][k];
        }

        uint best_idx0 = 0u;
        uint best_idx1 = 0u;
        uint best_sgn = 0u;
        half best_sc = half(rms);
        float best_err = 1e30f;
        float best_c[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };

        for (uint mi = 0u; mi < 9u; ++mi) {
            float s = float(half(rms * GRID9[mi]));
            float inv_s = (s > 1e-12f) ? (1.0f / s) : 0.0f;
            float r_acc[8];
            for (uint k = 0u; k < 8u; ++k) r_acc[k] = r_cross[ch][k];
            uint cur_idx0 = 0u;
            uint cur_idx1 = 0u;
            uint cur_sgn = 0u;

            for (int jj = 63; jj >= 0; --jj) {
                uint j = uint(jj);
                uint owner = j >> 1u;
                uint half_hi = j & 1u;
                uint off = half_hi << 2u;

                if (lane == owner) {
                    device const float* inv_j = invL + j * 16u;
                    for (uint k = 0u; k < 4u; ++k) {
                        float corr = 0.0f;
                        for (uint a = k; a < 4u; ++a) {
                            corr = fma(r_acc[off + a], inv_j[a * 4u + k], corr);
                        }
                        s_wt[sg][k] = w_rot[off + k] - corr;
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);

                float4 wt4 = float4(s_wt[sg][0], s_wt[sg][1], s_wt[sg][2], s_wt[sg][3]);
                float4 a4 = fabs(wt4) * inv_s;

                float bs = -1e30f;
                uint bi = 0u;
                uint base_i = lane * 8u;
                for (uint t = 0u; t < 8u; ++t) {
                    uint idx = base_i + t;
                    float sc = dot(s_cb[idx], a4) - s_hn2[idx];
                    if (sc > bs) { bs = sc; bi = idx; }
                }
                for (uint d = 16u; d > 0u; d >>= 1u) {
                    float os = simd_shuffle_xor(bs, d);
                    uint oi = simd_shuffle_xor(bi, d);
                    if (os > bs || (os == bs && oi < bi)) { bs = os; bi = oi; }
                }

                if (lane == owner) {
                    uint sgn4 = ((wt4.x < 0.0f) ? 1u : 0u)
                              | ((wt4.y < 0.0f) ? 2u : 0u)
                              | ((wt4.z < 0.0f) ? 4u : 0u)
                              | ((wt4.w < 0.0f) ? 8u : 0u);
                    if (half_hi == 0u) {
                        cur_idx0 = bi;
                        cur_sgn = (cur_sgn & 0xf0u) | sgn4;
                    } else {
                        cur_idx1 = bi;
                        cur_sgn = (cur_sgn & 0x0fu) | (sgn4 << 4u);
                    }
                    float4 cf = s_cb[bi];
                    float cv[4] = { cf.x, cf.y, cf.z, cf.w };
                    for (uint k = 0u; k < 4u; ++k) {
                        float cs = ((sgn4 & (1u << k)) != 0u) ? -cv[k] : cv[k];
                        s_c[sg][j * 4u + k] = cs;
                        s_ej[sg][k] = cs * s - w_rot[off + k];
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);

                if (lane < owner) {
                    uint base_r = b0 + j * 4u;
                    uint base_c = b0 + lane * 8u;
                    for (uint a = 0u; a < 4u; ++a) {
                        float ea = s_ej[sg][a];
                        device const float* lr = l_full + (base_r + a) * p.k + base_c;
                        for (uint k = 0u; k < 8u; ++k) {
                            r_acc[k] = fma(ea, lr[k], r_acc[k]);
                        }
                    }
                } else if (lane == owner && half_hi == 1u) {
                    uint base_r = b0 + j * 4u;
                    uint base_c = b0 + lane * 8u;
                    for (uint a = 0u; a < 4u; ++a) {
                        float ea = s_ej[sg][a];
                        device const float* lr = l_full + (base_r + a) * p.k + base_c;
                        for (uint k = 0u; k < 4u; ++k) {
                            r_acc[k] = fma(ea, lr[k], r_acc[k]);
                        }
                    }
                }
            }

            float cl[8];
            float l_num = 0.0f;
            float l_den = 0.0f;
            for (uint k = 0u; k < 8u; ++k) {
                uint col = lane * 8u + k;
                float acc = 0.0f;
                for (uint r = col; r < 256u; ++r) {
                    acc = fma(s_c[sg][r], l_full[(b0 + r) * p.k + (b0 + col)], acc);
                }
                cl[k] = acc;
                l_num = fma(wl[k], acc, l_num);
                l_den = fma(acc, acc, l_den);
            }
            float g_num = simd_sum(l_num);
            float g_den = simd_sum(l_den);
            half s_opt_h = half((g_den > 1e-12f) ? (g_num / g_den) : rms);
            float s_opt = float(s_opt_h);
            float l_err = 0.0f;
            for (uint k = 0u; k < 8u; ++k) {
                float d = cl[k] * s_opt - wl[k];
                l_err = fma(d, d, l_err);
            }
            float err = simd_sum(l_err);
            if (err < best_err) {
                best_err = err;
                best_sc = s_opt_h;
                best_idx0 = cur_idx0;
                best_idx1 = cur_idx1;
                best_sgn = cur_sgn;
                for (uint k = 0u; k < 8u; ++k) best_c[k] = s_c[sg][lane * 8u + k];
            }
        }

        device uchar* ch_out = out_q + ulong(row) * ulong(n_chunks * 96u) + ulong(ch) * 96ul;
        ch_out[lane * 2u] = uchar(best_idx0);
        ch_out[lane * 2u + 1u] = uchar(best_idx1);
        ch_out[64u + lane] = uchar(best_sgn);
        if (lane == 0u) {
            out_s[ulong(row) * ulong(n_chunks) + ulong(ch)] = best_sc;
        }

        if (ch > 0u) {
            float s_fin = float(best_sc);
            for (uint k = 0u; k < 8u; ++k) {
                s_w[sg][lane * 8u + k] = fma(best_c[k], s_fin, -w_rot[k]);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint dst_ch = 0u; dst_ch < ch; ++dst_ch) {
                uint d0 = dst_ch << 8u;
                for (uint k = 0u; k < 8u; ++k) {
                    uint col = d0 + lane * 8u + k;
                    float acc = r_cross[dst_ch][k];
                    for (uint r = 0u; r < 256u; ++r) {
                        acc = fma(s_w[sg][r], l_full[(b0 + r) * p.k + col], acc);
                    }
                    r_cross[dst_ch][k] = acc;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void pack_absvq8d256_ldlq_full_slab(
    device const uchar* mxfp4_q  [[buffer(0)]],
    device const uchar* mxfp4_s  [[buffer(1)]],
    device const uchar* cb_u8    [[buffer(2)]],
    device const float* l_full   [[buffer(3)]],
    device const float* inv_full [[buffer(4)]],
    device ushort* out_q         [[buffer(5)]],
    device half* out_s           [[buffer(6)]],
    constant LdlqParams& p       [[buffer(7)]],
    uint tgid                    [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint sg                      [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    threadgroup float4 s_cb0[256];
    threadgroup float4 s_cb1[256];
    threadgroup float s_hn2[256];
    threadgroup float s_w[4][256];
    threadgroup float s_c[4][256];
    threadgroup float s_ej[4][8];
    threadgroup float s_wt[4][8];
    for (uint i = tid; i < 256u; i += 128u) {
        uchar4 c0b = *(device const uchar4*)(cb_u8 + i * 8u);
        uchar4 c1b = *(device const uchar4*)(cb_u8 + i * 8u + 4u);
        float4 c0f = float4(c0b) * 0.015625f;
        float4 c1f = float4(c1b) * 0.015625f;
        s_cb0[i] = c0f;
        s_cb1[i] = c1f;
        s_hn2[i] = 0.5f * (dot(c0f, c0f) + dot(c1f, c1f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint row = tgid * 4u + sg;
    uint total_rows = p.n_exp * p.rows_per_exp;
    if (row >= total_rows) return;
    uint n_chunks = p.k >> 8u;

    device const uchar* q_row = mxfp4_q + ulong(row) * ulong(p.k >> 1u);
    device const uchar* s_row = mxfp4_s + ulong(row) * ulong(p.k >> 5u);

    float r_cross[4][8];
    for (uint c = 0u; c < 4u; ++c) {
        for (uint k = 0u; k < 8u; ++k) r_cross[c][k] = 0.0f;
    }

    for (int ch_i = int(n_chunks) - 1; ch_i >= 0; --ch_i) {
        uint ch = uint(ch_i);
        uint b0 = ch << 8u;
        device const float* invL = inv_full + ulong(ch) * 2048ul;

        float w_rot[8];
        load_mxfp4_chunk(q_row, s_row, b0, lane, w_rot);
        fwht256_simd(w_rot, lane);

        float sq = 0.0f;
        for (uint k = 0u; k < 8u; ++k) {
            s_w[sg][lane * 8u + k] = w_rot[k];
            sq = fma(w_rot[k], w_rot[k], sq);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        float rms = max(sqrt(simd_sum(sq) / 256.0f), 1e-8f);

        float wl[8];
        for (uint k = 0u; k < 8u; ++k) {
            uint col = lane * 8u + k;
            float acc = 0.0f;
            for (uint r = col; r < 256u; ++r) {
                acc = fma(s_w[sg][r], l_full[(b0 + r) * p.k + (b0 + col)], acc);
            }
            wl[k] = acc - r_cross[ch][k];
        }

        uint best_idx = 0u;
        uint best_sgn = 0u;
        half best_sc = half(rms);
        float best_err = 1e30f;
        float best_c[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };

        for (uint mi = 0u; mi < 9u; ++mi) {
            float s = float(half(rms * GRID9[mi]));
            float inv_s = (s > 1e-12f) ? (1.0f / s) : 0.0f;
            float r_acc[8];
            for (uint k = 0u; k < 8u; ++k) r_acc[k] = r_cross[ch][k];
            uint cur_idx = 0u;
            uint cur_sgn = 0u;

            for (int jj = 31; jj >= 0; --jj) {
                uint j = uint(jj);
                if (lane == j) {
                    device const float* inv_j = invL + j * 64u;
                    for (uint k = 0u; k < 8u; ++k) {
                        float corr = 0.0f;
                        for (uint a = k; a < 8u; ++a) {
                            corr = fma(r_acc[a], inv_j[a * 8u + k], corr);
                        }
                        s_wt[sg][k] = w_rot[k] - corr;
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);

                float4 wt0 = float4(s_wt[sg][0], s_wt[sg][1], s_wt[sg][2], s_wt[sg][3]);
                float4 wt1 = float4(s_wt[sg][4], s_wt[sg][5], s_wt[sg][6], s_wt[sg][7]);
                float4 a0 = fabs(wt0) * inv_s;
                float4 a1 = fabs(wt1) * inv_s;

                float bs = -1e30f;
                uint bi = 0u;
                uint base_i = lane * 8u;
                for (uint t = 0u; t < 8u; ++t) {
                    uint idx = base_i + t;
                    float sc = dot(s_cb0[idx], a0) + dot(s_cb1[idx], a1) - s_hn2[idx];
                    if (sc > bs) { bs = sc; bi = idx; }
                }
                for (uint d = 16u; d > 0u; d >>= 1u) {
                    float os = simd_shuffle_xor(bs, d);
                    uint oi = simd_shuffle_xor(bi, d);
                    if (os > bs || (os == bs && oi < bi)) { bs = os; bi = oi; }
                }

                if (lane == j) {
                    uint sgn = ((wt0.x < 0.0f) ? 1u : 0u)
                             | ((wt0.y < 0.0f) ? 2u : 0u)
                             | ((wt0.z < 0.0f) ? 4u : 0u)
                             | ((wt0.w < 0.0f) ? 8u : 0u)
                             | ((wt1.x < 0.0f) ? 16u : 0u)
                             | ((wt1.y < 0.0f) ? 32u : 0u)
                             | ((wt1.z < 0.0f) ? 64u : 0u)
                             | ((wt1.w < 0.0f) ? 128u : 0u);
                    cur_idx = bi;
                    cur_sgn = sgn;
                    float4 c0f = s_cb0[bi];
                    float4 c1f = s_cb1[bi];
                    float cv[8] = { c0f.x, c0f.y, c0f.z, c0f.w, c1f.x, c1f.y, c1f.z, c1f.w };
                    for (uint k = 0u; k < 8u; ++k) {
                        float cs = ((sgn & (1u << k)) != 0u) ? -cv[k] : cv[k];
                        s_c[sg][j * 8u + k] = cs;
                        s_ej[sg][k] = cs * s - w_rot[k];
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);

                if (lane < j) {
                    uint base_r = b0 + j * 8u;
                    uint base_c = b0 + lane * 8u;
                    for (uint a = 0u; a < 8u; ++a) {
                        float ea = s_ej[sg][a];
                        device const float* lr = l_full + (base_r + a) * p.k + base_c;
                        for (uint k = 0u; k < 8u; ++k) {
                            r_acc[k] = fma(ea, lr[k], r_acc[k]);
                        }
                    }
                }
            }

            float cl[8];
            float l_num = 0.0f;
            float l_den = 0.0f;
            for (uint k = 0u; k < 8u; ++k) {
                uint col = lane * 8u + k;
                float acc = 0.0f;
                for (uint r = col; r < 256u; ++r) {
                    acc = fma(s_c[sg][r], l_full[(b0 + r) * p.k + (b0 + col)], acc);
                }
                cl[k] = acc;
                l_num = fma(wl[k], acc, l_num);
                l_den = fma(acc, acc, l_den);
            }
            float g_num = simd_sum(l_num);
            float g_den = simd_sum(l_den);
            half s_opt_h = half((g_den > 1e-12f) ? (g_num / g_den) : rms);
            float s_opt = float(s_opt_h);
            float l_err = 0.0f;
            for (uint k = 0u; k < 8u; ++k) {
                float d = cl[k] * s_opt - wl[k];
                l_err = fma(d, d, l_err);
            }
            float err = simd_sum(l_err);
            if (err < best_err) {
                best_err = err;
                best_sc = s_opt_h;
                best_idx = cur_idx;
                best_sgn = cur_sgn;
                for (uint k = 0u; k < 8u; ++k) best_c[k] = s_c[sg][lane * 8u + k];
            }
        }

        out_q[ulong(row) * ulong(n_chunks * 32u) + ulong(ch) * 32ul + ulong(lane)]
            = ushort((best_idx & 0xffu) | (best_sgn << 8u));
        if (lane == 0u) {
            out_s[ulong(row) * ulong(n_chunks) + ulong(ch)] = best_sc;
        }

        if (ch > 0u) {
            float s_fin = float(best_sc);
            for (uint k = 0u; k < 8u; ++k) {
                s_w[sg][lane * 8u + k] = fma(best_c[k], s_fin, -w_rot[k]);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint dst_ch = 0u; dst_ch < ch; ++dst_ch) {
                uint d0 = dst_ch << 8u;
                for (uint k = 0u; k < 8u; ++k) {
                    uint col = d0 + lane * 8u + k;
                    float acc = r_cross[dst_ch][k];
                    for (uint r = 0u; r < 256u; ++r) {
                        acc = fma(s_w[sg][r], l_full[(b0 + r) * p.k + col], acc);
                    }
                    r_cross[dst_ch][k] = acc;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void pack_absvq8d256_ldlq_slab(
    device const uchar* mxfp4_q  [[buffer(0)]],
    device const uchar* mxfp4_s  [[buffer(1)]],
    device const uchar* cb_u8    [[buffer(2)]],
    device const float* l_mats   [[buffer(3)]],
    device const float* inv_diag [[buffer(4)]],
    device ushort* out_q         [[buffer(5)]],
    device half* out_s           [[buffer(6)]],
    constant LdlqParams& p       [[buffer(7)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint sg                      [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    threadgroup float4 s_cb0[256];
    threadgroup float4 s_cb1[256];
    threadgroup float s_hn2[256];
    threadgroup float s_w[4][256];
    threadgroup float s_c[4][256];
    threadgroup float s_ej[4][8];
    threadgroup float s_wt[4][8];
    for (uint i = tid; i < 256u; i += 128u) {
        uchar4 c0b = *(device const uchar4*)(cb_u8 + i * 8u);
        uchar4 c1b = *(device const uchar4*)(cb_u8 + i * 8u + 4u);
        float4 c0f = float4(c0b) * 0.015625f;
        float4 c1f = float4(c1b) * 0.015625f;
        s_cb0[i] = c0f;
        s_cb1[i] = c1f;
        s_hn2[i] = 0.5f * (dot(c0f, c0f) + dot(c1f, c1f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint row = tgid.x * 4u + sg;
    uint total_rows = p.n_exp * p.rows_per_exp;
    if (row >= total_rows) return;
    uint exp_idx = row / p.rows_per_exp;
    uint ch = tgid.y;
    uint n_chunks = p.k >> 8u;
    uint c0 = ch << 8u;
    uint chunk_id = (p.shared_l != 0u) ? ch : (exp_idx * n_chunks + ch);

    device const uchar* q_row = mxfp4_q + ulong(row) * ulong(p.k >> 1u);
    device const uchar* s_row = mxfp4_s + ulong(row) * ulong(p.k >> 5u);
    device const float* L = l_mats + ulong(chunk_id) * 65536ul;
    device const float* invL = inv_diag + ulong(chunk_id) * 2048ul;

    float w_rot[8];
    load_mxfp4_chunk(q_row, s_row, c0, lane, w_rot);
    fwht256_simd(w_rot, lane);

    float sq = 0.0f;
    for (uint k = 0u; k < 8u; ++k) {
        s_w[sg][lane * 8u + k] = w_rot[k];
        sq = fma(w_rot[k], w_rot[k], sq);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    float rms = max(sqrt(simd_sum(sq) / 256.0f), 1e-8f);

    float wl[8];
    for (uint k = 0u; k < 8u; ++k) {
        uint col = lane * 8u + k;
        float acc = 0.0f;
        for (uint r = col; r < 256u; ++r) {
            acc = fma(s_w[sg][r], L[r * 256u + col], acc);
        }
        wl[k] = acc;
    }

    uint best_idx = 0u;
    uint best_sgn = 0u;
    half best_sc = half(rms);
    float best_err = 1e30f;

    for (uint mi = 0u; mi < 9u; ++mi) {
        float s = float(half(rms * GRID9[mi]));
        float inv_s = (s > 1e-12f) ? (1.0f / s) : 0.0f;
        float r_acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
        uint cur_idx = 0u;
        uint cur_sgn = 0u;

        for (int jj = 31; jj >= 0; --jj) {
            uint j = uint(jj);
            if (lane == j) {
                if (j < 31u) {
                    device const float* inv_j = invL + j * 64u;
                    for (uint k = 0u; k < 8u; ++k) {
                        float corr = 0.0f;
                        for (uint a = k; a < 8u; ++a) {
                            corr = fma(r_acc[a], inv_j[a * 8u + k], corr);
                        }
                        s_wt[sg][k] = w_rot[k] - corr;
                    }
                } else {
                    for (uint k = 0u; k < 8u; ++k) s_wt[sg][k] = w_rot[k];
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            float4 wt0 = float4(s_wt[sg][0], s_wt[sg][1], s_wt[sg][2], s_wt[sg][3]);
            float4 wt1 = float4(s_wt[sg][4], s_wt[sg][5], s_wt[sg][6], s_wt[sg][7]);
            float4 a0 = fabs(wt0) * inv_s;
            float4 a1 = fabs(wt1) * inv_s;

            float bs = -1e30f;
            uint bi = 0u;
            uint base_i = lane * 8u;
            for (uint t = 0u; t < 8u; ++t) {
                uint idx = base_i + t;
                float sc = dot(s_cb0[idx], a0) + dot(s_cb1[idx], a1) - s_hn2[idx];
                if (sc > bs) { bs = sc; bi = idx; }
            }
            for (uint d = 16u; d > 0u; d >>= 1u) {
                float os = simd_shuffle_xor(bs, d);
                uint oi = simd_shuffle_xor(bi, d);
                if (os > bs || (os == bs && oi < bi)) { bs = os; bi = oi; }
            }

            if (lane == j) {
                uint sgn = ((wt0.x < 0.0f) ? 1u : 0u)
                         | ((wt0.y < 0.0f) ? 2u : 0u)
                         | ((wt0.z < 0.0f) ? 4u : 0u)
                         | ((wt0.w < 0.0f) ? 8u : 0u)
                         | ((wt1.x < 0.0f) ? 16u : 0u)
                         | ((wt1.y < 0.0f) ? 32u : 0u)
                         | ((wt1.z < 0.0f) ? 64u : 0u)
                         | ((wt1.w < 0.0f) ? 128u : 0u);
                cur_idx = bi;
                cur_sgn = sgn;
                float4 c0f = s_cb0[bi];
                float4 c1f = s_cb1[bi];
                float cv[8] = { c0f.x, c0f.y, c0f.z, c0f.w, c1f.x, c1f.y, c1f.z, c1f.w };
                for (uint k = 0u; k < 8u; ++k) {
                    float cs = ((sgn & (1u << k)) != 0u) ? -cv[k] : cv[k];
                    s_c[sg][j * 8u + k] = cs;
                    s_ej[sg][k] = cs * s - w_rot[k];
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            if (lane < j) {
                uint base_r = j * 8u;
                uint base_c = lane * 8u;
                for (uint a = 0u; a < 8u; ++a) {
                    float ea = s_ej[sg][a];
                    device const float* lr = L + (base_r + a) * 256u + base_c;
                    for (uint k = 0u; k < 8u; ++k) {
                        r_acc[k] = fma(ea, lr[k], r_acc[k]);
                    }
                }
            }
        }

        float cl[8];
        float l_num = 0.0f;
        float l_den = 0.0f;
        for (uint k = 0u; k < 8u; ++k) {
            uint col = lane * 8u + k;
            float acc = 0.0f;
            for (uint r = col; r < 256u; ++r) {
                acc = fma(s_c[sg][r], L[r * 256u + col], acc);
            }
            cl[k] = acc;
            l_num = fma(wl[k], acc, l_num);
            l_den = fma(acc, acc, l_den);
        }
        float g_num = simd_sum(l_num);
        float g_den = simd_sum(l_den);
        half s_opt_h = half((g_den > 1e-12f) ? (g_num / g_den) : rms);
        float s_opt = float(s_opt_h);
        float l_err = 0.0f;
        for (uint k = 0u; k < 8u; ++k) {
            float d = cl[k] * s_opt - wl[k];
            l_err = fma(d, d, l_err);
        }
        float err = simd_sum(l_err);
        if (err < best_err) {
            best_err = err;
            best_sc = s_opt_h;
            best_idx = cur_idx;
            best_sgn = cur_sgn;
        }
    }

    out_q[ulong(row) * ulong(n_chunks * 32u) + ulong(ch) * 32ul + ulong(lane)]
        = ushort((best_idx & 0xffu) | (best_sgn << 8u));
    if (lane == 0u) {
        out_s[ulong(row) * ulong(n_chunks) + ulong(ch)] = best_sc;
    }
}

kernel void pack_absvq8d16_ldlq_slab(
    device const uchar* mxfp4_q  [[buffer(0)]],
    device const uchar* mxfp4_s  [[buffer(1)]],
    device const uchar* cb_u8    [[buffer(2)]],
    device const float* l_mats   [[buffer(3)]],
    device const float* inv_diag [[buffer(4)]],
    device uchar* out_q          [[buffer(5)]],
    device half* out_s           [[buffer(6)]],
    constant LdlqParams& p       [[buffer(7)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint sg                      [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    threadgroup float4 s_cb0[16];
    threadgroup float4 s_cb1[16];
    threadgroup float s_hn2[16];
    threadgroup float s_w[4][256];
    threadgroup float s_c[4][256];
    threadgroup float s_ej[4][8];
    if (tid < 16u) {
        uchar4 c0b = *(device const uchar4*)(cb_u8 + tid * 8u);
        uchar4 c1b = *(device const uchar4*)(cb_u8 + tid * 8u + 4u);
        float4 c0f = float4(c0b) * 0.015625f;
        float4 c1f = float4(c1b) * 0.015625f;
        s_cb0[tid] = c0f;
        s_cb1[tid] = c1f;
        s_hn2[tid] = 0.5f * (dot(c0f, c0f) + dot(c1f, c1f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint row = tgid.x * 4u + sg;
    uint total_rows = p.n_exp * p.rows_per_exp;
    if (row >= total_rows) return;
    uint exp_idx = row / p.rows_per_exp;
    uint ch = tgid.y;
    uint n_chunks = p.k >> 8u;
    uint c0 = ch << 8u;
    uint chunk_id = (p.shared_l != 0u) ? ch : (exp_idx * n_chunks + ch);

    device const uchar* q_row = mxfp4_q + ulong(row) * ulong(p.k >> 1u);
    device const uchar* s_row = mxfp4_s + ulong(row) * ulong(p.k >> 5u);
    device const float* L = l_mats + ulong(chunk_id) * 65536ul;
    device const float* invL = inv_diag + ulong(chunk_id) * 2048ul;

    float w_rot[8];
    load_mxfp4_chunk(q_row, s_row, c0, lane, w_rot);
    fwht256_simd(w_rot, lane);

    float sq = 0.0f;
    for (uint k = 0u; k < 8u; ++k) {
        s_w[sg][lane * 8u + k] = w_rot[k];
        sq = fma(w_rot[k], w_rot[k], sq);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    float rms = max(sqrt(simd_sum(sq) / 256.0f), 1e-8f);

    // Precompute wl[0..8] = (w_rot @ L)[lane*8 .. lane*8+7]
    float wl[8];
    for (uint k = 0u; k < 8u; ++k) {
        uint col = lane * 8u + k;
        float acc = 0.0f;
        for (uint r = col; r < 256u; ++r) {
            acc = fma(s_w[sg][r], L[r * 256u + col], acc);
        }
        wl[k] = acc;
    }

    uint best_idx = 0u;
    uint best_sgn = 0u;
    half best_sc = half(rms);
    float best_err = 1e30f;

    for (uint mi = 0u; mi < 9u; ++mi) {
        float s = float(half(rms * GRID9[mi]));
        float inv_s = (s > 1e-12f) ? (1.0f / s) : 0.0f;
        float r_acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
        uint cur_idx = 0u;
        uint cur_sgn = 0u;

        for (int jj = 31; jj >= 0; --jj) {
            uint j = uint(jj);
            if (lane == j) {
                float wt[8];
                if (j < 31u) {
                    device const float* inv_j = invL + j * 64u;
                    for (uint k = 0u; k < 8u; ++k) {
                        float corr = 0.0f;
                        for (uint a = k; a < 8u; ++a) {
                            corr = fma(r_acc[a], inv_j[a * 8u + k], corr);
                        }
                        wt[k] = w_rot[k] - corr;
                    }
                } else {
                    for (uint k = 0u; k < 8u; ++k) wt[k] = w_rot[k];
                }
                uint sgn = 0u;
                float aw[8];
                for (uint k = 0u; k < 8u; ++k) {
                    if (wt[k] < 0.0f) sgn |= (1u << k);
                    aw[k] = fabs(wt[k]) * inv_s;
                }
                float4 a0 = float4(aw[0], aw[1], aw[2], aw[3]);
                float4 a1 = float4(aw[4], aw[5], aw[6], aw[7]);
                float bs = -1e30f;
                uint idx = 0u;
                for (uint i = 0u; i < 16u; ++i) {
                    float sc = dot(s_cb0[i], a0) + dot(s_cb1[i], a1) - s_hn2[i];
                    if (sc > bs) { bs = sc; idx = i; }
                }
                cur_idx = idx;
                cur_sgn = sgn;
                float4 c0f = s_cb0[idx];
                float4 c1f = s_cb1[idx];
                float cv[8] = { c0f.x, c0f.y, c0f.z, c0f.w, c1f.x, c1f.y, c1f.z, c1f.w };
                for (uint k = 0u; k < 8u; ++k) {
                    float cs = ((sgn & (1u << k)) != 0u) ? -cv[k] : cv[k];
                    s_c[sg][j * 8u + k] = cs;
                    s_ej[sg][k] = cs * s - w_rot[k];
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (lane < j) {
                uint base_r = j * 8u;
                uint base_c = lane * 8u;
                for (uint a = 0u; a < 8u; ++a) {
                    float ea = s_ej[sg][a];
                    device const float* lr = L + (base_r + a) * 256u + base_c;
                    for (uint k = 0u; k < 8u; ++k) {
                        r_acc[k] = fma(ea, lr[k], r_acc[k]);
                    }
                }
            }
        }

        // Compute cl[0..8] = (c_signed @ L)[lane*8 .. lane*8+7]
        float cl[8];
        float l_num = 0.0f;
        float l_den = 0.0f;
        for (uint k = 0u; k < 8u; ++k) {
            uint col = lane * 8u + k;
            float acc = 0.0f;
            for (uint r = col; r < 256u; ++r) {
                acc = fma(s_c[sg][r], L[r * 256u + col], acc);
            }
            cl[k] = acc;
            l_num = fma(wl[k], acc, l_num);
            l_den = fma(acc, acc, l_den);
        }
        float g_num = simd_sum(l_num);
        float g_den = simd_sum(l_den);
        half s_opt_h = half((g_den > 1e-12f) ? (g_num / g_den) : rms);
        float s_opt = float(s_opt_h);
        float l_err = 0.0f;
        for (uint k = 0u; k < 8u; ++k) {
            float d = cl[k] * s_opt - wl[k];
            l_err = fma(d, d, l_err);
        }
        float err = simd_sum(l_err);
        if (err < best_err) {
            best_err = err;
            best_sc = s_opt_h;
            best_idx = cur_idx;
            best_sgn = cur_sgn;
        }
    }

    uint pair_idx = simd_shuffle_xor(best_idx, 1u);
    device uchar* ch_out = out_q + ulong(row) * ulong(n_chunks * 48u) + ulong(ch) * 48ul;
    if ((lane & 1u) == 0u) {
        ch_out[lane >> 1u] = uchar((best_idx & 0xfu) | ((pair_idx & 0xfu) << 4u));
    }
    ch_out[16u + lane] = uchar(best_sgn);
    if (lane == 0u) {
        out_s[ulong(row) * ulong(n_chunks) + ulong(ch)] = best_sc;
    }
}
";

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct PackParams {
        n_rows: u32,
        k: u32,
        group_shift: u32,
        grid_mode: u32,
        n_cd: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct LdlqParams {
        n_exp: u32,
        rows_per_exp: u32,
        k: u32,
        shared_l: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct GhParams {
        n_rows: u32,
        dim: u32,
        clamp_scale: f32,
        inv_clamp: f32,
    }

    pub(crate) struct MetalPacker {
        dev: MetalDevice,
        _lib: MetalLibrary,
        p_4d256: MetalPipeline,
        p_8d256: MetalPipeline,
        p_8d16: MetalPipeline,
        p_8d16_ldlq: MetalPipeline,
        p_4d256_ldlq_full: MetalPipeline,
        p_8d256_ldlq_full: MetalPipeline,
        p_8d256_ldlq: MetalPipeline,
        p_w2_gh: MetalPipeline,
        cb_4d256: siphon_runtime::metal::device::MetalBuffer,
        cb_8d256: siphon_runtime::metal::device::MetalBuffer,
        cb_8d16: siphon_runtime::metal::device::MetalBuffer,
        grid_mode: u32,
        n_cd: u32,
    }

    impl MetalPacker {
        pub(crate) fn new() -> Result<Self> {
            let dev = MetalDevice::system_default()?;
            let lib = dev.compile_source(PACK_MSL)?;
            let p_4d256 = dev.create_pipeline(&lib, "pack_absvq4d256_slab")?;
            let p_8d256 = dev.create_pipeline(&lib, "pack_absvq8d256_slab")?;
            let p_8d16 = dev.create_pipeline(&lib, "pack_absvq8d16_slab")?;
            let p_8d16_ldlq = dev.create_pipeline(&lib, "pack_absvq8d16_ldlq_slab")?;
            let p_4d256_ldlq_full = dev.create_pipeline(&lib, "pack_absvq4d256_ldlq_full_slab")?;
            let p_8d256_ldlq_full = dev.create_pipeline(&lib, "pack_absvq8d256_ldlq_full_slab")?;
            let p_8d256_ldlq = dev.create_pipeline(&lib, "pack_absvq8d256_ldlq_slab")?;
            let p_w2_gh = dev.create_pipeline(&lib, "compute_w2_gh_sqrt_slab")?;
            let cb_4d256 = dev.buffer_from_bytes(ABSVQ_4D256_CB)?;
            let cb_8d256 = dev.buffer_from_bytes(ABSVQ_256_CB)?;
            let cb_8d16 = dev.buffer_from_bytes(ABSVQ_8D16_CB)?;
            let grid_mode = std::env::var("SIPHON_PACK_GRID")
                .ok()
                .and_then(|s| s.parse::<u32>().ok())
                .unwrap_or(9);
            let n_cd = std::env::var("SIPHON_PACK_CD")
                .ok()
                .and_then(|s| s.parse::<u32>().ok())
                .unwrap_or(if grid_mode >= 5 { 2 } else { 1 });
            Ok(Self {
                dev,
                _lib: lib,
                p_4d256,
                p_8d256,
                p_8d16,
                p_8d16_ldlq,
                p_4d256_ldlq_full,
                p_8d256_ldlq_full,
                p_8d256_ldlq,
                p_w2_gh,
                cb_4d256,
                cb_8d256,
                cb_8d16,
                grid_mode,
                n_cd,
            })
        }

        #[expect(
            clippy::cast_possible_truncation,
            clippy::too_many_arguments,
            reason = "dimensions fit in u32; explicit slab and covariance inputs"
        )]
        pub(crate) fn compute_w2_gh_sqrt_weights(
            &self,
            w1_q: &[u8],
            w1_s: &[u8],
            mu: &[f32],
            cov: &[f32],
            n_rows: usize,
            dim: usize,
            clamp_scale: f32,
        ) -> Result<Vec<f32>> {
            let b_q = self.dev.buffer_from_bytes(w1_q)?;
            let b_s = self.dev.buffer_from_bytes(w1_s)?;
            let mu_b: Vec<u8> = mu.iter().flat_map(|v| v.to_le_bytes()).collect();
            let cov_b: Vec<u8> = cov.iter().flat_map(|v| v.to_le_bytes()).collect();
            let b_mu = self.dev.buffer_from_bytes(&mu_b)?;
            let b_cov = self.dev.buffer_from_bytes(&cov_b)?;
            let out_d = self.dev.alloc_buffer(n_rows * 4)?;
            let params = GhParams {
                n_rows: n_rows as u32,
                dim: dim as u32,
                clamp_scale,
                inv_clamp: 1.0 / clamp_scale,
            };
            let mut cmd = self.dev.begin_cmd()?;
            cmd.dispatch(
                &self.p_w2_gh,
                ((n_rows as u32).div_ceil(32), 1, 1),
                (128, 1, 1),
                &[(&b_q, 0), (&b_s, 0), (&b_mu, 0), (&b_cov, 0), (&out_d, 0)],
                Some(&params),
            );
            cmd.commit_and_wait()?;
            let res: Vec<f32> = out_d
                .as_bytes()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect();
            Ok(res)
        }

        #[expect(
            clippy::cast_possible_truncation,
            clippy::too_many_arguments,
            reason = "dimensions fit in u32; explicit slab buffers"
        )]
        pub(crate) fn encode_w1_full_ldlq_slab(
            &self,
            w1_q: &[u8],
            w1_s: &[u8],
            l_full: &[f32],
            inv_full: &[f32],
            n_rows: usize,
            k: usize,
            fmt: MoeMatrixFormat,
        ) -> Result<(Vec<u8>, Vec<u8>, f32)> {
            let n_chunks = k / 256;
            anyhow::ensure!(
                n_chunks <= 4,
                "encode_w1_full_ldlq_slab supports up to 4 chunks (k <= 1024)"
            );
            let (pipe, cb, row_bytes) = match fmt {
                MoeMatrixFormat::AbsVq4d256 => {
                    (&self.p_4d256_ldlq_full, &self.cb_4d256, n_chunks * 96)
                }
                MoeMatrixFormat::AbsVq8d256 => {
                    (&self.p_8d256_ldlq_full, &self.cb_8d256, n_chunks * 64)
                }
                _ => anyhow::bail!("encode_w1_full_ldlq_slab only supports 4D-256 and 8D-256"),
            };
            let l_bytes: Vec<u8> = l_full.iter().flat_map(|v| v.to_le_bytes()).collect();
            let inv_bytes: Vec<u8> = inv_full.iter().flat_map(|v| v.to_le_bytes()).collect();
            let b_l = self.dev.buffer_from_bytes(&l_bytes)?;
            let b_inv = self.dev.buffer_from_bytes(&inv_bytes)?;

            let batch_rows = 262_144usize;
            let mut full_q = vec![0u8; n_rows * row_bytes];
            let mut full_s = vec![0u8; n_rows * n_chunks * 2];
            let q_stride = k / 2;
            let s_stride = k / 32;
            let mut r0 = 0usize;
            while r0 < n_rows {
                let take = batch_rows.min(n_rows - r0);
                let b_q = self
                    .dev
                    .buffer_from_bytes(&w1_q[r0 * q_stride..(r0 + take) * q_stride])?;
                let b_s = self
                    .dev
                    .buffer_from_bytes(&w1_s[r0 * s_stride..(r0 + take) * s_stride])?;
                let out_q = self.dev.alloc_buffer(take * row_bytes)?;
                let out_s = self.dev.alloc_buffer(take * n_chunks * 2)?;
                let params = LdlqParams {
                    n_exp: 1,
                    rows_per_exp: take as u32,
                    k: k as u32,
                    shared_l: 1,
                };
                let mut cmd = self.dev.begin_cmd()?;
                cmd.dispatch(
                    pipe,
                    ((take as u32).div_ceil(4), 1, 1),
                    (128, 1, 1),
                    &[
                        (&b_q, 0),
                        (&b_s, 0),
                        (cb, 0),
                        (&b_l, 0),
                        (&b_inv, 0),
                        (&out_q, 0),
                        (&out_s, 0),
                    ],
                    Some(&params),
                );
                cmd.commit_and_wait()?;
                full_q[r0 * row_bytes..(r0 + take) * row_bytes].copy_from_slice(out_q.as_bytes());
                full_s[r0 * n_chunks * 2..(r0 + take) * n_chunks * 2]
                    .copy_from_slice(out_s.as_bytes());
                r0 += take;
            }
            Ok((full_q, full_s, 1.0))
        }

        #[expect(clippy::cast_possible_truncation, reason = "dimensions fit in u32")]
        pub(crate) fn encode_w1_8d16_shared_ldlq_slab(
            &self,
            w1_q: &[u8],
            w1_s: &[u8],
            l_all: &[f32],
            inv_all: &[f32],
            n_rows: usize,
            k: usize,
        ) -> Result<(Vec<u8>, Vec<u8>, f32)> {
            let n_chunks = k / 256;
            let row_bytes = n_chunks * 48;
            let l_bytes: Vec<u8> = l_all.iter().flat_map(|v| v.to_le_bytes()).collect();
            let inv_bytes: Vec<u8> = inv_all.iter().flat_map(|v| v.to_le_bytes()).collect();
            let b_l = self.dev.buffer_from_bytes(&l_bytes)?;
            let b_inv = self.dev.buffer_from_bytes(&inv_bytes)?;

            let batch_rows = 262_144usize;
            let mut full_q = vec![0u8; n_rows * row_bytes];
            let mut full_s = vec![0u8; n_rows * n_chunks * 2];
            let q_stride = k / 2;
            let s_stride = k / 32;
            let mut r0 = 0usize;
            while r0 < n_rows {
                let take = batch_rows.min(n_rows - r0);
                let b_q = self
                    .dev
                    .buffer_from_bytes(&w1_q[r0 * q_stride..(r0 + take) * q_stride])?;
                let b_s = self
                    .dev
                    .buffer_from_bytes(&w1_s[r0 * s_stride..(r0 + take) * s_stride])?;
                let out_q = self.dev.alloc_buffer(take * row_bytes)?;
                let out_s = self.dev.alloc_buffer(take * n_chunks * 2)?;
                let params = LdlqParams {
                    n_exp: 1,
                    rows_per_exp: take as u32,
                    k: k as u32,
                    shared_l: 1,
                };
                let mut cmd = self.dev.begin_cmd()?;
                cmd.dispatch(
                    &self.p_8d16_ldlq,
                    ((take as u32).div_ceil(4), n_chunks as u32, 1),
                    (128, 1, 1),
                    &[
                        (&b_q, 0),
                        (&b_s, 0),
                        (&self.cb_8d16, 0),
                        (&b_l, 0),
                        (&b_inv, 0),
                        (&out_q, 0),
                        (&out_s, 0),
                    ],
                    Some(&params),
                );
                cmd.commit_and_wait()?;
                full_q[r0 * row_bytes..(r0 + take) * row_bytes].copy_from_slice(out_q.as_bytes());
                full_s[r0 * n_chunks * 2..(r0 + take) * n_chunks * 2]
                    .copy_from_slice(out_s.as_bytes());
                r0 += take;
            }
            Ok((full_q, full_s, 1.0))
        }

        #[expect(
            clippy::cast_possible_truncation,
            clippy::too_many_arguments,
            reason = "dimensions fit in u32; explicit slab buffers and expert dimensions"
        )]
        pub(crate) fn encode_w2_ldlq_slab(
            &self,
            w2_q: &[u8],
            w2_s: &[u8],
            d_weights: &[f32],
            n_exp: usize,
            rows_per_exp: usize,
            k: usize,
            damp: f32,
            fmt: MoeMatrixFormat,
        ) -> Result<(Vec<u8>, Vec<u8>, f32)> {
            let n_chunks = k / 256;
            let (pipe, cb, row_bytes) = match fmt {
                MoeMatrixFormat::AbsVq8d16 => (&self.p_8d16_ldlq, &self.cb_8d16, n_chunks * 48),
                MoeMatrixFormat::AbsVq8d256 => (&self.p_8d256_ldlq, &self.cb_8d256, n_chunks * 64),
                _ => anyhow::bail!("encode_w2_ldlq_slab only supports 8D-16 and 8D-256"),
            };
            let n_rows = n_exp * rows_per_exp;
            let mut full_q = vec![0u8; n_rows * row_bytes];
            let mut full_s = vec![0u8; n_rows * n_chunks * 2];

            // Batch 64 experts per GPU dispatch (~256 MiB Cholesky L scratch).
            let batch_exp = 64usize;
            let q_exp_bytes = rows_per_exp * (k / 2);
            let s_exp_bytes = rows_per_exp * (k / 32);
            let payload_exp_bytes = rows_per_exp * row_bytes;
            let scale_exp_bytes = rows_per_exp * n_chunks * 2;
            let n_threads = std::thread::available_parallelism()
                .map_or(1, std::num::NonZeroUsize::get)
                .min(batch_exp);

            let mut e0 = 0usize;
            while e0 < n_exp {
                let take_e = batch_exp.min(n_exp - e0);
                let total_chunks = take_e * n_chunks;
                let mut l_all = vec![0.0f32; total_chunks * 65536];
                let mut inv_all = vec![0.0f32; total_chunks * 2048];

                // Build 256x256 lower Cholesky + 8x8 inv_diag in parallel across CPU cores (~0.02s/batch).
                let per_t = take_e.div_ceil(n_threads);
                std::thread::scope(|scope| {
                    let mut l_rem = l_all.as_mut_slice();
                    let mut i_rem = inv_all.as_mut_slice();
                    let mut le0 = 0usize;
                    while le0 < take_e {
                        let t_e = per_t.min(take_e - le0);
                        let (l_sl, l_next) = l_rem.split_at_mut(t_e * n_chunks * 65536);
                        let (i_sl, i_next) = i_rem.split_at_mut(t_e * n_chunks * 2048);
                        l_rem = l_next;
                        i_rem = i_next;
                        let ge_start = e0 + le0;
                        le0 += t_e;
                        scope.spawn(move || {
                            for te in 0..t_e {
                                let d_exp =
                                    &d_weights[(ge_start + te) * k..(ge_start + te + 1) * k];
                                for ch in 0..n_chunks {
                                    let mut d_ch = [0.0f32; 256];
                                    d_ch.copy_from_slice(&d_exp[ch * 256..(ch + 1) * 256]);
                                    let (lm, id) = build_hadamard_ldlq_factors_256(&d_ch, damp);
                                    let cid = te * n_chunks + ch;
                                    l_sl[cid * 65536..(cid + 1) * 65536].copy_from_slice(&lm);
                                    i_sl[cid * 2048..(cid + 1) * 2048].copy_from_slice(&id);
                                }
                            }
                        });
                    }
                });

                let b_q = self
                    .dev
                    .buffer_from_bytes(&w2_q[e0 * q_exp_bytes..(e0 + take_e) * q_exp_bytes])?;
                let b_s = self
                    .dev
                    .buffer_from_bytes(&w2_s[e0 * s_exp_bytes..(e0 + take_e) * s_exp_bytes])?;
                let l_bytes: Vec<u8> = l_all.iter().flat_map(|v| v.to_le_bytes()).collect();
                let inv_bytes: Vec<u8> = inv_all.iter().flat_map(|v| v.to_le_bytes()).collect();
                let b_l = self.dev.buffer_from_bytes(&l_bytes)?;
                let b_inv = self.dev.buffer_from_bytes(&inv_bytes)?;
                let out_q = self.dev.alloc_buffer(take_e * payload_exp_bytes)?;
                let out_s = self.dev.alloc_buffer(take_e * scale_exp_bytes)?;
                let params = LdlqParams {
                    n_exp: take_e as u32,
                    rows_per_exp: rows_per_exp as u32,
                    k: k as u32,
                    shared_l: 0,
                };
                let mut cmd = self.dev.begin_cmd()?;
                cmd.dispatch(
                    pipe,
                    (
                        ((take_e * rows_per_exp) as u32).div_ceil(4),
                        n_chunks as u32,
                        1,
                    ),
                    (128, 1, 1),
                    &[
                        (&b_q, 0),
                        (&b_s, 0),
                        (cb, 0),
                        (&b_l, 0),
                        (&b_inv, 0),
                        (&out_q, 0),
                        (&out_s, 0),
                    ],
                    Some(&params),
                );
                cmd.commit_and_wait()?;
                full_q[e0 * payload_exp_bytes..(e0 + take_e) * payload_exp_bytes]
                    .copy_from_slice(out_q.as_bytes());
                full_s[e0 * scale_exp_bytes..(e0 + take_e) * scale_exp_bytes]
                    .copy_from_slice(out_s.as_bytes());
                e0 += take_e;
            }
            Ok((full_q, full_s, 1.0))
        }

        #[expect(clippy::cast_possible_truncation, reason = "dimensions fit in u32")]
        pub(crate) fn encode_slab(
            &self,
            mxfp4_q: &[u8],
            mxfp4_s: &[u8],
            n_rows: usize,
            k: usize,
            fmt: MoeMatrixFormat,
            group_shift: u32,
        ) -> Result<(Vec<u8>, Vec<u8>, f32)> {
            let (pipe, cb, row_bytes) = match fmt {
                MoeMatrixFormat::AbsVq4d256 => (&self.p_4d256, &self.cb_4d256, (k / 256) * 96),
                MoeMatrixFormat::AbsVq8d256 => (&self.p_8d256, &self.cb_8d256, (k / 256) * 64),
                MoeMatrixFormat::AbsVq8d16 => (&self.p_8d16, &self.cb_8d16, (k / 256) * 48),
                MoeMatrixFormat::Mxfp4
                | MoeMatrixFormat::Nvfp4
                | MoeMatrixFormat::AbsVq4096
                | MoeMatrixFormat::QtipV2K3
                | MoeMatrixFormat::QtipV2K4
                | MoeMatrixFormat::QtipV2K5
                | MoeMatrixFormat::QtipV2K6
                | MoeMatrixFormat::QtipV2K7
                | MoeMatrixFormat::T16K2
                | MoeMatrixFormat::T16K3
                | MoeMatrixFormat::T16K4
                | MoeMatrixFormat::T16K5
                | MoeMatrixFormat::T16K6
                | MoeMatrixFormat::T16K7
                | MoeMatrixFormat::T16K8 => {
                    return Ok(quantize_mxfp4_slab(
                        mxfp4_q,
                        mxfp4_s,
                        n_rows,
                        k,
                        fmt,
                        group_shift,
                    ));
                }
            };
            let b_q = self.dev.buffer_from_bytes(mxfp4_q)?;
            let b_s = self.dev.buffer_from_bytes(mxfp4_s)?;
            let out_q = self.dev.alloc_buffer(n_rows * row_bytes)?;
            let out_s = self.dev.alloc_buffer(n_rows * (k >> group_shift) * 2)?;
            let params = PackParams {
                n_rows: n_rows as u32,
                k: k as u32,
                group_shift,
                grid_mode: self.grid_mode,
                n_cd: self.n_cd,
            };
            let mut cmd = self.dev.begin_cmd()?;
            cmd.dispatch(
                pipe,
                ((n_rows as u32).div_ceil(4), 1, 1),
                (128, 1, 1),
                &[(&b_q, 0), (&b_s, 0), (cb, 0), (&out_q, 0), (&out_s, 0)],
                Some(&params),
            );
            cmd.commit_and_wait()?;
            Ok((out_q.as_bytes().to_vec(), out_s.as_bytes().to_vec(), 1.0))
        }
    }
}

/// Packs a native Mistral 5 (`NemoChonk`) checkpoint directory into a ready-to-serve quantized
/// Hugging Face directory with sharded `.safetensors`, `model.safetensors.index.json`,
/// `siphon_quant.json`, and copied config/tokenizer assets.
///
/// # Errors
///
/// Returns an error if reading the source checkpoint, encoding weights, or writing shards fails.
pub fn pack_mistral5_checkpoint(
    src_dir: impl AsRef<Path>,
    dst_dir: impl AsRef<Path>,
    recipe: PackRecipe,
) -> Result<PackSummary> {
    let env_calib = std::env::var_os("SIPHON_CALIB_LAT")
        .filter(|s| !s.is_empty())
        .map(std::path::PathBuf::from);
    pack_mistral5_checkpoint_with_calib(src_dir, dst_dir, recipe, env_calib.as_deref())
}

/// Packs a native Mistral 5 (`NemoChonk`) checkpoint with optional shared `Sigma_lat` calibration
/// (`lat_cov.bin`) enabling V3 Full-`768x768` cross-chunk `W1` LDLQ + `GH^0.5` `W2` LDLQ and
/// Zero-1.5-bit layouts for `5090-maxq` and `5090-1m`.
///
/// # Errors
///
/// Returns an error if reading the source checkpoint, loading calibration stats, encoding weights,
/// or writing shards fails.
#[expect(
    clippy::too_many_lines,
    clippy::cast_precision_loss,
    clippy::similar_names,
    reason = "end-to-end sequential Mistral 5 checkpoint packer with w1/w2 q/s slab names"
)]
pub fn pack_mistral5_checkpoint_with_calib(
    src_dir: impl AsRef<Path>,
    dst_dir: impl AsRef<Path>,
    recipe: PackRecipe,
    calib_lat_path: Option<&Path>,
) -> Result<PackSummary> {
    let t0 = Instant::now();
    let src_dir = src_dir.as_ref();
    let dst_dir = dst_dir.as_ref();

    ensure!(
        Mistral5Config::is_mistral5_dir(src_dir),
        "{} is not a Mistral 5 checkpoint (missing params.json with hybrid_layer_pattern)",
        src_dir.display()
    );
    let cfg = Mistral5Config::load(src_dir)?;
    let ckpt = Checkpoint::open(src_dir)?;
    let specs = cfg.block_specs()?;
    let sublayer_blocks = cfg.sublayer_blocks()?;
    let mc = cfg
        .moe
        .as_ref()
        .context("Mistral 5 packer requires `moe` config in params.json")?;
    let lat_calib: Option<LatentCovCalib> = calib_lat_path
        .map(|p| {
            eprintln!(
                "[pack] loading shared Sigma_lat calibration from {}...",
                p.display()
            );
            LatentCovCalib::load(p)
        })
        .transpose()?;
    let recipe_id = recipe.recipe_id(lat_calib.is_some());

    let mut by_canon: HashMap<String, String> = HashMap::new();
    let mut non_expert_raws: Vec<(String, String)> = Vec::new();
    for (raw_name, _) in ckpt.tensors() {
        if let Some(canon) = canonicalize_weight_name(raw_name, &sublayer_blocks) {
            by_canon.insert(canon.clone(), raw_name.to_owned());
            if !is_routed_expert_tensor(raw_name) {
                non_expert_raws.push((raw_name.to_owned(), canon));
            }
        } else if raw_name.starts_with("mtp_") && !raw_name.ends_with(".qscale_weight") {
            by_canon.insert(raw_name.to_owned(), raw_name.to_owned());
            if !is_routed_expert_tensor(raw_name) {
                non_expert_raws.push((raw_name.to_owned(), raw_name.to_owned()));
            }
        }
    }
    non_expert_raws.sort_by(|a, b| a.0.cmp(&b.0));

    let mut writer = ShardWriter::new(dst_dir)?;

    // Copy non-weight tokenizer / config / license files.
    for fname in [
        "params.json",
        "tekken.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "LICENSE",
        "LICENSE.md",
    ] {
        let p = src_dir.join(fname);
        if p.is_file() {
            fs::copy(&p, dst_dir.join(fname))
                .with_context(|| format!("copying {fname} to {}", dst_dir.display()))?;
        }
    }

    #[cfg(target_os = "macos")]
    let gpu_packer = if recipe.contiguous_moe_slabs() {
        Some(metal_enc::MetalPacker::new()?)
    } else {
        None
    };

    // 1. Write all non-MoE text tensors (quantizing dense matrices to INT8 when requested).
    eprintln!(
        "[pack] recipe={recipe_id} | processing {} non-expert text tensors (dense_int8={})...",
        non_expert_raws.len(),
        recipe.quantize_dense_int8()
    );
    for (raw_name, canon) in &non_expert_raws {
        let entry = ckpt
            .get(raw_name)
            .with_context(|| format!("missing tensor `{raw_name}`"))?;
        if recipe.quantize_dense_int8()
            && is_quantizable_dense_canon(canon)
            && entry.dtype == Dtype::BF16
            && entry.shape.len() == 2
        {
            let rows = entry.shape[0];
            let cols = entry.shape[1];
            let (q_bytes, s_vec) =
                quantize_bf16_slices_to_int8_host(&[(ckpt.bytes(entry), rows)], cols);
            let s_bytes: Vec<u8> = s_vec.iter().flat_map(|v| v.to_le_bytes()).collect();
            let scale_name = if let Some(stem) = raw_name.strip_suffix(".weight") {
                format!("{stem}.int8_scale")
            } else {
                format!("{raw_name}.int8_scale")
            };
            writer.push(raw_name.clone(), "I8", vec![rows, cols], q_bytes)?;
            writer.push(scale_name, "F32", vec![rows], s_bytes)?;
        } else {
            writer.push(
                raw_name.clone(),
                dtype_str(entry.dtype)?,
                entry.shape.clone(),
                ckpt.bytes(entry).to_vec(),
            )?;
        }
    }

    // Build reverse map from block_idx -> raw sublayer index for MoE layers.
    let mut block_to_moe_sublayer: HashMap<usize, usize> = HashMap::new();
    for (sub_idx, &blk_idx) in sublayer_blocks.iter().enumerate() {
        if ckpt
            .get(&format!("layers.{sub_idx}.experts.0.w1.weight"))
            .is_some()
        {
            block_to_moe_sublayer.insert(blk_idx, sub_idx);
        }
    }

    let moe_prec = recipe.moe_precision();
    let n_exp = mc.num_experts;
    let w1_q_row = mc.expert_hidden_dim * (mc.expert_latent_dim / 2);
    let w1_s_row = mc.expert_hidden_dim * (mc.expert_latent_dim / 32);
    let w2_q_row = mc.expert_latent_dim * (mc.expert_hidden_dim / 2);
    let w2_s_row = mc.expert_latent_dim * (mc.expert_hidden_dim / 32);

    let v3_layout = std::env::var("SIPHON_V3_LAYOUT").unwrap_or_default();
    let w1_damp = std::env::var("SIPHON_W1_DAMP")
        .ok()
        .and_then(|s| s.parse::<f32>().ok())
        .unwrap_or(ABSVQ_W1_SIGMA_DAMP);
    let w2_gh_damp = std::env::var("SIPHON_W2_DAMP")
        .ok()
        .and_then(|s| s.parse::<f32>().ok())
        .unwrap_or(ABSVQ_W2_GH_DAMP);
    let w2_gh_all =
        std::env::var("SIPHON_W2_GH_ALL").is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
    let clamp_scale = cfg.squared_relu_tanh_clamp_scale;

    let mut manifest_layers: BTreeMap<String, BlockMoeQuantSpec> = BTreeMap::new();
    let pack_one_moe = |writer: &mut ShardWriter,
                        canon_prefix: &str,
                        raw_prefix: &str,
                        block_idx: Option<usize>|
     -> Result<BlockMoeQuantSpec> {
        let (mut w1_fmt, mut w2_fmt, gshift) = moe_prec.block_formats(block_idx);
        if let Some(b) = block_idx
            && lat_calib.is_some()
        {
            match recipe {
                PackRecipe::Siphon5090MaxQ => match v3_layout.as_str() {
                    "v2" => {}
                    "v3c" => {
                        w1_fmt = if NEMO_V3C_W1_4D256_BLOCKS.contains(&b) {
                            MoeMatrixFormat::AbsVq4d256
                        } else {
                            MoeMatrixFormat::AbsVq8d256
                        };
                        w2_fmt = if NEMO_V3C_W2_4D256_BLOCKS.contains(&b) {
                            MoeMatrixFormat::AbsVq4d256
                        } else {
                            MoeMatrixFormat::AbsVq8d256
                        };
                    }
                    "all8d256" | "v3light" => {
                        w1_fmt = MoeMatrixFormat::AbsVq8d256;
                        w2_fmt = MoeMatrixFormat::AbsVq8d256;
                    }
                    // Default V3 5090-maxq (Zero-1.5-bit): 18 W1 4D-256 + 10 W1 8D-256 + ALL 28 W2 8D-256.
                    _ => {
                        w1_fmt = if NEMO_V3_W1_8D256_BLOCKS.contains(&b) {
                            MoeMatrixFormat::AbsVq8d256
                        } else {
                            MoeMatrixFormat::AbsVq4d256
                        };
                        w2_fmt = MoeMatrixFormat::AbsVq8d256;
                    }
                },
                PackRecipe::Siphon5090_1M => {
                    // V3 5090-1m (Zero-1.5-bit, ~26.28 GiB VRAM w/ host embed + MTP): all 28 W1/W2 = 8D-256.
                    w1_fmt = MoeMatrixFormat::AbsVq8d256;
                    w2_fmt = MoeMatrixFormat::AbsVq8d256;
                }
                PackRecipe::Siphon24G => {
                    // V3 24g (~23.10 GiB VRAM w/ host embed + MTP): 22 W1 8D-256 + 6 W1 8D-16 + 28 W2 8D-16.
                    w1_fmt = if NEMO_LOW6_W1_BLOCKS.contains(&b) {
                        MoeMatrixFormat::AbsVq8d16
                    } else {
                        MoeMatrixFormat::AbsVq8d256
                    };
                    w2_fmt = MoeMatrixFormat::AbsVq8d16;
                }
                PackRecipe::Nvfp4 => {}
            }
        }
        let mut h_w1_q = vec![0u8; n_exp * w1_q_row];
        let mut h_w1_s = vec![0u8; n_exp * w1_s_row];
        let mut h_w2_q = vec![0u8; n_exp * w2_q_row];
        let mut h_w2_s = vec![0u8; n_exp * w2_s_row];
        for e in 0..n_exp {
            let e_w1q = ckpt
                .get(
                    by_canon
                        .get(&format!("{canon_prefix}.{e}.w1.weight"))
                        .context("missing w1.weight")?,
                )
                .context("missing raw w1.weight")?;
            let e_w1s = ckpt
                .get(
                    by_canon
                        .get(&format!("{canon_prefix}.{e}.w1.weight_scale"))
                        .context("missing w1.weight_scale")?,
                )
                .context("missing raw w1.weight_scale")?;
            let e_w2q = ckpt
                .get(
                    by_canon
                        .get(&format!("{canon_prefix}.{e}.w2.weight"))
                        .context("missing w2.weight")?,
                )
                .context("missing raw w2.weight")?;
            let e_w2s = ckpt
                .get(
                    by_canon
                        .get(&format!("{canon_prefix}.{e}.w2.weight_scale"))
                        .context("missing w2.weight_scale")?,
                )
                .context("missing raw w2.weight_scale")?;
            h_w1_q[e * w1_q_row..(e + 1) * w1_q_row].copy_from_slice(ckpt.bytes(e_w1q));
            h_w1_s[e * w1_s_row..(e + 1) * w1_s_row].copy_from_slice(ckpt.bytes(e_w1s));
            h_w2_q[e * w2_q_row..(e + 1) * w2_q_row].copy_from_slice(ckpt.bytes(e_w2q));
            h_w2_s[e * w2_s_row..(e + 1) * w2_s_row].copy_from_slice(ckpt.bytes(e_w2s));
        }

        let encode = |q: &[u8],
                      s: &[u8],
                      rows: usize,
                      k: usize,
                      fmt: MoeMatrixFormat|
         -> Result<(Vec<u8>, Vec<u8>, f32)> {
            #[cfg(target_os = "macos")]
            if let Some(gp) = gpu_packer.as_ref() {
                return gp.encode_slab(q, s, rows, k, fmt, gshift);
            }
            Ok(quantize_mxfp4_slab(q, s, rows, k, fmt, gshift))
        };

        let lat_layer = block_idx.and_then(|b| lat_calib.as_ref().and_then(|c| c.layer_index(b)));
        let use_w1_sigma = gshift == 8
            && lat_layer.is_some()
            && matches!(
                w1_fmt,
                MoeMatrixFormat::AbsVq4d256
                    | MoeMatrixFormat::AbsVq8d256
                    | MoeMatrixFormat::AbsVq8d16
            );
        let (q1, s1, gs1) =
            if use_w1_sigma && let (Some(cal), Some(li)) = (lat_calib.as_ref(), lat_layer) {
                let n_w1_rows = n_exp * mc.expert_hidden_dim;
                if w1_fmt == MoeMatrixFormat::AbsVq8d16 {
                    let (l_all, inv_all) = cal.build_w1_ldlq_factors(li, 8, w1_damp);
                    #[cfg(target_os = "macos")]
                    let res = if let Some(gp) = gpu_packer.as_ref() {
                        gp.encode_w1_8d16_shared_ldlq_slab(
                            &h_w1_q,
                            &h_w1_s,
                            &l_all,
                            &inv_all,
                            n_w1_rows,
                            mc.expert_latent_dim,
                        )?
                    } else {
                        let (q, s) = quantize_mxfp4_slab_to_absvq8d16_ldlq_shared(
                            &h_w1_q,
                            &h_w1_s,
                            &l_all,
                            &inv_all,
                            n_w1_rows,
                            mc.expert_latent_dim,
                        );
                        (q, s, 1.0)
                    };
                    #[cfg(not(target_os = "macos"))]
                    let res = {
                        let (q, s) = quantize_mxfp4_slab_to_absvq8d16_ldlq_shared(
                            &h_w1_q,
                            &h_w1_s,
                            &l_all,
                            &inv_all,
                            n_w1_rows,
                            mc.expert_latent_dim,
                        );
                        (q, s, 1.0)
                    };
                    res
                } else {
                    let blk_sz = if w1_fmt == MoeMatrixFormat::AbsVq4d256 {
                        4
                    } else {
                        8
                    };
                    let (l_full, inv_full) = cal.build_w1_full_ldlq_factors(li, blk_sz, w1_damp);
                    #[cfg(target_os = "macos")]
                    let res = if let Some(gp) = gpu_packer.as_ref() {
                        gp.encode_w1_full_ldlq_slab(
                            &h_w1_q,
                            &h_w1_s,
                            &l_full,
                            &inv_full,
                            n_w1_rows,
                            mc.expert_latent_dim,
                            w1_fmt,
                        )?
                    } else if w1_fmt == MoeMatrixFormat::AbsVq4d256 {
                        let (q, s) = quantize_mxfp4_slab_to_absvq4d256_ldlq_full(
                            &h_w1_q,
                            &h_w1_s,
                            &l_full,
                            &inv_full,
                            n_w1_rows,
                            mc.expert_latent_dim,
                        );
                        (q, s, 1.0)
                    } else {
                        let (q, s) = quantize_mxfp4_slab_to_absvq8d256_ldlq_full(
                            &h_w1_q,
                            &h_w1_s,
                            &l_full,
                            &inv_full,
                            n_w1_rows,
                            mc.expert_latent_dim,
                        );
                        (q, s, 1.0)
                    };
                    #[cfg(not(target_os = "macos"))]
                    let res = if w1_fmt == MoeMatrixFormat::AbsVq4d256 {
                        let (q, s) = quantize_mxfp4_slab_to_absvq4d256_ldlq_full(
                            &h_w1_q,
                            &h_w1_s,
                            &l_full,
                            &inv_full,
                            n_w1_rows,
                            mc.expert_latent_dim,
                        );
                        (q, s, 1.0)
                    } else {
                        let (q, s) = quantize_mxfp4_slab_to_absvq8d256_ldlq_full(
                            &h_w1_q,
                            &h_w1_s,
                            &l_full,
                            &inv_full,
                            n_w1_rows,
                            mc.expert_latent_dim,
                        );
                        (q, s, 1.0)
                    };
                    res
                }
            } else {
                encode(
                    &h_w1_q,
                    &h_w1_s,
                    n_exp * mc.expert_hidden_dim,
                    mc.expert_latent_dim,
                    w1_fmt,
                )?
            };

        let use_w2_gh = gshift == 8
            && lat_layer.is_some()
            && matches!(
                w2_fmt,
                MoeMatrixFormat::AbsVq8d256 | MoeMatrixFormat::AbsVq8d16
            )
            && block_idx.is_some_and(|b| {
                w2_gh_all
                    || if v3_layout == "v3c" {
                        NEMO_GH_W2_BLOCKS_V3C.contains(&b)
                    } else if w2_fmt == MoeMatrixFormat::AbsVq8d256 {
                        NEMO_GH_W2_BLOCKS_8D256.contains(&b)
                    } else {
                        NEMO_GH_W2_BLOCKS.contains(&b)
                    }
            });
        let use_early_ldlq = !use_w2_gh
            && lat_calib.is_none()
            && w2_fmt == MoeMatrixFormat::AbsVq8d16
            && gshift == 8
            && block_idx.is_some_and(|b| NEMO_EARLY_LDLQ_W2_BLOCKS.contains(&b));
        let (q2, s2, gs2) = if use_w2_gh
            && let (Some(cal), Some(li)) = (lat_calib.as_ref(), lat_layer)
        {
            let n_w1_rows = n_exp * mc.expert_hidden_dim;
            #[cfg(target_os = "macos")]
            let d_gh = if let Some(gp) = gpu_packer.as_ref() {
                gp.compute_w2_gh_sqrt_weights(
                    &h_w1_q,
                    &h_w1_s,
                    cal.mu_layer(li),
                    cal.cov_layer(li),
                    n_w1_rows,
                    mc.expert_latent_dim,
                    clamp_scale,
                )?
            } else {
                cal.compute_w2_gh_sqrt_weights(li, &h_w1_q, &h_w1_s, n_w1_rows, clamp_scale)
            };
            #[cfg(not(target_os = "macos"))]
            let d_gh = cal.compute_w2_gh_sqrt_weights(li, &h_w1_q, &h_w1_s, n_w1_rows, clamp_scale);

            #[cfg(target_os = "macos")]
            let res = if let Some(gp) = gpu_packer.as_ref() {
                gp.encode_w2_ldlq_slab(
                    &h_w2_q,
                    &h_w2_s,
                    &d_gh,
                    n_exp,
                    mc.expert_latent_dim,
                    mc.expert_hidden_dim,
                    w2_gh_damp,
                    w2_fmt,
                )?
            } else if w2_fmt == MoeMatrixFormat::AbsVq8d256 {
                let (q, s) = quantize_mxfp4_slab_to_absvq8d256_ldlq_diag(
                    &h_w2_q,
                    &h_w2_s,
                    &d_gh,
                    n_exp,
                    mc.expert_latent_dim,
                    mc.expert_hidden_dim,
                    w2_gh_damp,
                );
                (q, s, 1.0)
            } else {
                let (q, s) = quantize_mxfp4_slab_to_absvq8d16_ldlq(
                    &h_w2_q,
                    &h_w2_s,
                    &d_gh,
                    n_exp,
                    mc.expert_latent_dim,
                    mc.expert_hidden_dim,
                    w2_gh_damp,
                );
                (q, s, 1.0)
            };
            #[cfg(not(target_os = "macos"))]
            let res = if w2_fmt == MoeMatrixFormat::AbsVq8d256 {
                let (q, s) = quantize_mxfp4_slab_to_absvq8d256_ldlq_diag(
                    &h_w2_q,
                    &h_w2_s,
                    &d_gh,
                    n_exp,
                    mc.expert_latent_dim,
                    mc.expert_hidden_dim,
                    w2_gh_damp,
                );
                (q, s, 1.0)
            } else {
                let (q, s) = quantize_mxfp4_slab_to_absvq8d16_ldlq(
                    &h_w2_q,
                    &h_w2_s,
                    &d_gh,
                    n_exp,
                    mc.expert_latent_dim,
                    mc.expert_hidden_dim,
                    w2_gh_damp,
                );
                (q, s, 1.0)
            };
            res
        } else if use_early_ldlq {
            let w1_norm4 = compute_w1_row_norm4_from_mxfp4(
                &h_w1_q,
                &h_w1_s,
                n_exp * mc.expert_hidden_dim,
                mc.expert_latent_dim,
            );
            #[cfg(target_os = "macos")]
            let res = if let Some(gp) = gpu_packer.as_ref() {
                gp.encode_w2_ldlq_slab(
                    &h_w2_q,
                    &h_w2_s,
                    &w1_norm4,
                    n_exp,
                    mc.expert_latent_dim,
                    mc.expert_hidden_dim,
                    ABSVQ_LDLQ_DAMP,
                    MoeMatrixFormat::AbsVq8d16,
                )?
            } else {
                let (q, s) = quantize_mxfp4_slab_to_absvq8d16_ldlq(
                    &h_w2_q,
                    &h_w2_s,
                    &w1_norm4,
                    n_exp,
                    mc.expert_latent_dim,
                    mc.expert_hidden_dim,
                    ABSVQ_LDLQ_DAMP,
                );
                (q, s, 1.0)
            };
            #[cfg(not(target_os = "macos"))]
            let res = {
                let (q, s) = quantize_mxfp4_slab_to_absvq8d16_ldlq(
                    &h_w2_q,
                    &h_w2_s,
                    &w1_norm4,
                    n_exp,
                    mc.expert_latent_dim,
                    mc.expert_hidden_dim,
                    ABSVQ_LDLQ_DAMP,
                );
                (q, s, 1.0)
            };
            res
        } else {
            encode(
                &h_w2_q,
                &h_w2_s,
                n_exp * mc.expert_latent_dim,
                mc.expert_hidden_dim,
                w2_fmt,
            )?
        };

        if recipe.contiguous_moe_slabs() {
            let s1_dtype = if w1_fmt == MoeMatrixFormat::Mxfp4 {
                "U8"
            } else if w1_fmt == MoeMatrixFormat::Nvfp4 {
                "F8_E4M3"
            } else {
                "F16"
            };
            let s2_dtype = if w2_fmt == MoeMatrixFormat::Mxfp4 {
                "U8"
            } else if w2_fmt == MoeMatrixFormat::Nvfp4 {
                "F8_E4M3"
            } else {
                "F16"
            };
            let w1_q_cols = q1.len() / (n_exp * mc.expert_hidden_dim);
            let w1_s_cols = if s1_dtype == "F16" {
                s1.len() / (n_exp * mc.expert_hidden_dim * 2)
            } else {
                s1.len() / (n_exp * mc.expert_hidden_dim)
            };
            let w2_q_cols = q2.len() / (n_exp * mc.expert_latent_dim);
            let w2_s_cols = if s2_dtype == "F16" {
                s2.len() / (n_exp * mc.expert_latent_dim * 2)
            } else {
                s2.len() / (n_exp * mc.expert_latent_dim)
            };
            writer.push(
                format!("{raw_prefix}.w1.weight"),
                "U8",
                vec![n_exp, mc.expert_hidden_dim, w1_q_cols],
                q1,
            )?;
            writer.push(
                format!("{raw_prefix}.w1.scale"),
                s1_dtype,
                vec![n_exp, mc.expert_hidden_dim, w1_s_cols],
                s1,
            )?;
            writer.push(
                format!("{raw_prefix}.w2.weight"),
                "U8",
                vec![n_exp, mc.expert_latent_dim, w2_q_cols],
                q2,
            )?;
            writer.push(
                format!("{raw_prefix}.w2.scale"),
                s2_dtype,
                vec![n_exp, mc.expert_latent_dim, w2_s_cols],
                s2,
            )?;
        } else {
            // Standard per-expert NVFP4 format (`F8_E4M3` block-16 `weight_scale` + layer `F32` `weight_scale_2`).
            let nv1_s_row = mc.expert_hidden_dim * (mc.expert_latent_dim / 16);
            let nv2_s_row = mc.expert_latent_dim * (mc.expert_hidden_dim / 16);
            for e in 0..n_exp {
                writer.push(
                    format!("{raw_prefix}.{e}.w1.weight"),
                    "U8",
                    vec![mc.expert_hidden_dim, mc.expert_latent_dim / 2],
                    q1[e * w1_q_row..(e + 1) * w1_q_row].to_vec(),
                )?;
                writer.push(
                    format!("{raw_prefix}.{e}.w1.weight_scale"),
                    "F8_E4M3",
                    vec![mc.expert_hidden_dim, mc.expert_latent_dim / 16],
                    s1[e * nv1_s_row..(e + 1) * nv1_s_row].to_vec(),
                )?;
                writer.push(
                    format!("{raw_prefix}.{e}.w2.weight"),
                    "U8",
                    vec![mc.expert_latent_dim, mc.expert_hidden_dim / 2],
                    q2[e * w2_q_row..(e + 1) * w2_q_row].to_vec(),
                )?;
                writer.push(
                    format!("{raw_prefix}.{e}.w2.weight_scale"),
                    "F8_E4M3",
                    vec![mc.expert_latent_dim, mc.expert_hidden_dim / 16],
                    s2[e * nv2_s_row..(e + 1) * nv2_s_row].to_vec(),
                )?;
            }
            writer.push(
                format!("{raw_prefix}.w1.weight_scale_2"),
                "F32",
                vec![1],
                gs1.to_le_bytes().to_vec(),
            )?;
            writer.push(
                format!("{raw_prefix}.w2.weight_scale_2"),
                "F32",
                vec![1],
                gs2.to_le_bytes().to_vec(),
            )?;
        }

        let spec = BlockMoeQuantSpec {
            w1: w1_fmt,
            w2: w2_fmt,
            group_shift: Some(gshift),
            w1_global_scale: gs1,
            w2_global_scale: gs2,
        };
        eprintln!(
            "[pack]   {raw_prefix:<24} | W1={w1_fmt:?} (gs={gs1:.4e}) | W2={w2_fmt:?} (gs={gs2:.4e}) | {:.1}s",
            t0.elapsed().as_secs_f64()
        );
        Ok(spec)
    };

    // 2. Pack all 28 main MoE layers.
    for spec in &specs {
        if spec.ffn != Mistral5FfnType::Moe {
            continue;
        }
        let b = spec.block_idx;
        let &sub = block_to_moe_sublayer
            .get(&b)
            .with_context(|| format!("missing raw sublayer index for MoE block {b}"))?;
        let blk_spec = pack_one_moe(
            &mut writer,
            &format!("blocks.{b}.mlp.experts"),
            &format!("layers.{sub}.experts"),
            Some(b),
        )?;
        manifest_layers.insert(b.to_string(), blk_spec);
    }

    // 3. Pack optional bundled MTP MoE layer.
    let mtp_moe = if by_canon.contains_key("mtp_layers.0.experts.0.w1.weight") {
        Some(pack_one_moe(
            &mut writer,
            "mtp_layers.0.experts",
            "mtp_layers.0.experts",
            None,
        )?)
    } else {
        None
    };

    let (num_shards, num_tensors, total_weight_bytes) = writer.finish()?;

    // 4. Write `siphon_quant.json`.
    let manifest = SiphonQuantManifest {
        format: "siphon-mistral5-v1".to_owned(),
        recipe: recipe_id.to_owned(),
        dense_precision: if recipe.quantize_dense_int8() {
            "int8".to_owned()
        } else {
            "bf16".to_owned()
        },
        default_kv_precision: recipe.default_kv_precision(),
        moe_group_shift: moe_prec.group_shift(),
        contiguous_moe_slabs: recipe.contiguous_moe_slabs(),
        moe_layers: manifest_layers,
        mtp_moe,
    };
    fs::write(
        dst_dir.join("siphon_quant.json"),
        serde_json::to_string_pretty(&manifest)?,
    )?;

    let elapsed = t0.elapsed().as_secs_f64();
    eprintln!(
        "[pack] DONE: {recipe_id} | {num_shards} shards, {num_tensors} tensors, {:.2} GiB total in {elapsed:.1}s -> {}",
        total_weight_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        dst_dir.display()
    );
    Ok(PackSummary {
        recipe: recipe_id.to_owned(),
        num_shards,
        num_tensors,
        total_weight_bytes,
        elapsed_secs: elapsed,
    })
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;
    use half::f16;
    use siphon_runtime::absvq::{
        ABSVQ_4D256_CB, ABSVQ_8D16_CB, ABSVQ_256_CB, dequant_mxfp4_row, dequant_row_absvq4d256,
        dequant_row_absvq8d16, dequant_row_absvq256,
    };

    #[test]
    #[expect(
        clippy::many_single_char_names,
        clippy::cast_possible_truncation,
        clippy::too_many_lines,
        clippy::similar_names,
        reason = "compact matrix/SQNR test notation across AbsVQ modes and Metal-vs-CPU LDLQ"
    )]
    fn metal_packer_matches_cpu_sqnr_across_all_absvq_modes() {
        let packer = metal_enc::MetalPacker::new().expect("MetalPacker");
        let n_rows = 16usize;
        let k = 768usize;
        let mut st = 0x1234_5678_9abc_def0u64;
        let mut q = vec![0u8; n_rows * (k / 2)];
        let mut s = vec![0u8; n_rows * (k / 32)];
        for b in &mut q {
            st = st.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            *b = (st >> 56) as u8;
        }
        for b in &mut s {
            st = st.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            *b = 122 + ((st >> 60) as u8 % 5);
        }

        let mut ref_f32 = vec![0.0f32; n_rows * k];
        for r in 0..n_rows {
            dequant_mxfp4_row(
                &q[r * (k / 2)..(r + 1) * (k / 2)],
                &s[r * (k / 32)..(r + 1) * (k / 32)],
                &mut ref_f32[r * k..(r + 1) * k],
            );
        }

        for (fmt, min_snr) in [
            (MoeMatrixFormat::AbsVq4d256, 13.5f32),
            (MoeMatrixFormat::AbsVq8d256, 8.0f32),
            (MoeMatrixFormat::AbsVq8d16, 5.5f32),
        ] {
            let (pq, ps, _) = packer.encode_slab(&q, &s, n_rows, k, fmt, 8).expect("gpu");
            let scales: Vec<f16> = ps
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| f16::from_le_bytes(c))
                .collect();
            let mut sig = 0.0f64;
            let mut nse = 0.0f64;
            for r in 0..n_rows {
                let s_row = &scales[r * (k >> 8)..(r + 1) * (k >> 8)];
                let dq = match fmt {
                    MoeMatrixFormat::AbsVq4d256 => {
                        let rb = (k / 256) * 96;
                        dequant_row_absvq4d256(&pq[r * rb..(r + 1) * rb], s_row, ABSVQ_4D256_CB, 8)
                    }
                    MoeMatrixFormat::AbsVq8d256 => {
                        let rb = (k / 256) * 64;
                        let codes: Vec<u16> = pq[r * rb..(r + 1) * rb]
                            .as_chunks::<2>()
                            .0
                            .iter()
                            .map(|&c| u16::from_le_bytes(c))
                            .collect();
                        dequant_row_absvq256(&codes, s_row, ABSVQ_256_CB, 8)
                    }
                    MoeMatrixFormat::AbsVq8d16 => {
                        let rb = (k / 256) * 48;
                        dequant_row_absvq8d16(&pq[r * rb..(r + 1) * rb], s_row, ABSVQ_8D16_CB, 8)
                    }
                    _ => unreachable!(),
                };
                for c in 0..k {
                    let a = f64::from(ref_f32[r * k + c]);
                    let b = f64::from(dq[c]);
                    sig += a * a;
                    nse += (a - b) * (a - b);
                }
            }
            let snr = (10.0 * (sig / nse).log10()) as f32;
            assert!(
                snr >= min_snr,
                "{fmt:?} Metal packer SQNR {snr:.2} dB < {min_snr}"
            );
        }

        // Verify Metal GPU Block-8 LDLQ matches CPU LDLQ H-weighted SQNR and beats unweighted 8D-16.
        let n_exp = 2usize;
        let rows_per_exp = 8usize;
        let mut d_aniso = vec![0.05f32; n_exp * k];
        for (i, slot) in d_aniso.iter_mut().enumerate() {
            if (i * 37 + 11) % 5 == 0 {
                *slot = 10.0;
            }
        }
        let (gpu_q, gpu_s, _) = packer
            .encode_w2_ldlq_slab(
                &q,
                &s,
                &d_aniso,
                n_exp,
                rows_per_exp,
                k,
                ABSVQ_LDLQ_DAMP,
                MoeMatrixFormat::AbsVq8d16,
            )
            .expect("gpu ldlq");
        let (cpu_q, cpu_s) = quantize_mxfp4_slab_to_absvq8d16_ldlq(
            &q,
            &s,
            &d_aniso,
            n_exp,
            rows_per_exp,
            k,
            ABSVQ_LDLQ_DAMP,
        );
        let (base_q, base_s, _) = packer
            .encode_slab(&q, &s, n_rows, k, MoeMatrixFormat::AbsVq8d16, 8)
            .expect("gpu base");
        let h_sqnr = |pq: &[u8], ps: &[u8]| -> f32 {
            let scs: Vec<f16> = ps
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| f16::from_le_bytes(c))
                .collect();
            let rb = (k / 256) * 48;
            let mut sig = 0.0f64;
            let mut nse = 0.0f64;
            for r in 0..n_rows {
                let e = r / rows_per_exp;
                let dq = dequant_row_absvq8d16(
                    &pq[r * rb..(r + 1) * rb],
                    &scs[r * (k >> 8)..(r + 1) * (k >> 8)],
                    ABSVQ_8D16_CB,
                    8,
                );
                for c in 0..k {
                    let a = f64::from(ref_f32[r * k + c]);
                    let b = f64::from(dq[c]);
                    let w = f64::from(d_aniso[e * k + c]);
                    sig += a * a * w;
                    nse += (a - b) * (a - b) * w;
                }
            }
            (10.0 * (sig / nse).log10()) as f32
        };
        let snr_base = h_sqnr(&base_q, &base_s);
        let snr_cpu = h_sqnr(&cpu_q, &cpu_s);
        let snr_gpu = h_sqnr(&gpu_q, &gpu_s);
        assert!(
            snr_gpu > snr_base + 1.5,
            "Metal LDLQ H-SQNR {snr_gpu:.2} dB should beat unweighted {snr_base:.2} dB by > 1.5 dB"
        );
        assert!(
            (snr_gpu - snr_cpu).abs() < 0.15,
            "Metal LDLQ ({snr_gpu:.2} dB) should match CPU LDLQ ({snr_cpu:.2} dB)"
        );

        // Verify Metal GPU V3 kernels: 4D-256 shared LDLQ, 8D-256 shared + per-expert LDLQ, and GH^0.5.
        let mut h_sig = vec![0.0f32; k * k];
        for i in 0..k {
            h_sig[i * k + i] = d_aniso[i];
        }
        // Add strong cross-chunk rank-2 covariance coupling across all 768 dims!
        for i in 0..k {
            #[expect(clippy::cast_precision_loss, reason = "test index")]
            let ui = ((i as f32) * 0.13).sin();
            #[expect(clippy::cast_precision_loss, reason = "test index")]
            let u2 = ((i as f32) * 0.29).cos();
            for j in 0..k {
                #[expect(clippy::cast_precision_loss, reason = "test index")]
                let vj = ((j as f32) * 0.13).sin();
                #[expect(clippy::cast_precision_loss, reason = "test index")]
                let v2 = ((j as f32) * 0.29).cos();
                h_sig[i * k + j] += 25.0 * ui * vj + 15.0 * u2 * v2;
            }
        }
        let cal = LatentCovCalib {
            moe_blocks: vec![3],
            dim: k,
            mu: (0..k)
                .map(|i| {
                    #[expect(clippy::cast_precision_loss, reason = "test index")]
                    let f = ((i as f32) * 0.07).cos() * 0.25;
                    f
                })
                .collect(),
            sig: h_sig.clone(),
            cov: h_sig.clone(),
        };
        let gh_cpu = cal.compute_w2_gh_sqrt_weights(0, &q, &s, n_rows, 16.0);
        let gh_gpu = packer
            .compute_w2_gh_sqrt_weights(&q, &s, cal.mu_layer(0), cal.cov_layer(0), n_rows, k, 16.0)
            .expect("gpu gh");
        for (idx, (&a, &b)) in gh_cpu.iter().zip(&gh_gpu).enumerate() {
            let rel = (a - b).abs() / a.abs().max(1e-4);
            assert!(
                rel < 5e-3,
                "GH^0.5 GPU vs CPU mismatch at row {idx}: cpu={a} gpu={b} (rel={rel})"
            );
        }

        let quad_h = |dq_all: &[f32]| -> f32 {
            let mut sig = 0.0f64;
            let mut nse = 0.0f64;
            for r in 0..n_rows {
                let rf = &ref_f32[r * k..(r + 1) * k];
                let df = &dq_all[r * k..(r + 1) * k];
                for i in 0..k {
                    let ri = f64::from(rf[i]);
                    let ei = ri - f64::from(df[i]);
                    for j in 0..k {
                        let h = f64::from(h_sig[i * k + j]);
                        sig += ri * h * f64::from(rf[j]);
                        nse += ei * h * (f64::from(rf[j]) - f64::from(df[j]));
                    }
                }
            }
            (10.0 * (sig / nse).log10()) as f32
        };

        // 4D-256 full 768x768 cross-chunk Sigma_lat LDLQ parity
        let (l4, inv4) = cal.build_w1_full_ldlq_factors(0, 4, ABSVQ_W1_SIGMA_DAMP);
        let (gpu4_q, gpu4_s, _) = packer
            .encode_w1_full_ldlq_slab(&q, &s, &l4, &inv4, n_rows, k, MoeMatrixFormat::AbsVq4d256)
            .expect("gpu 4d full ldlq");
        let (cpu4_q, cpu4_s) =
            quantize_mxfp4_slab_to_absvq4d256_ldlq_full(&q, &s, &l4, &inv4, n_rows, k);
        let (base4_q, base4_s, _) = packer
            .encode_slab(&q, &s, n_rows, k, MoeMatrixFormat::AbsVq4d256, 8)
            .expect("gpu 4d base");
        let dq4 = |pq: &[u8], ps: &[u8]| -> Vec<f32> {
            let scs: Vec<f16> = ps
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| f16::from_le_bytes(c))
                .collect();
            let rb = (k / 256) * 96;
            let mut out = Vec::with_capacity(n_rows * k);
            for r in 0..n_rows {
                out.extend_from_slice(&dequant_row_absvq4d256(
                    &pq[r * rb..(r + 1) * rb],
                    &scs[r * (k >> 8)..(r + 1) * (k >> 8)],
                    ABSVQ_4D256_CB,
                    8,
                ));
            }
            out
        };
        let snr4_base = quad_h(&dq4(&base4_q, &base4_s));
        let snr4_cpu = quad_h(&dq4(&cpu4_q, &cpu4_s));
        let snr4_gpu = quad_h(&dq4(&gpu4_q, &gpu4_s));
        assert!(
            snr4_gpu > snr4_base + 2.5,
            "Metal 4D-256 full-768 LDLQ ({snr4_gpu:.2} dB) should beat unweighted ({snr4_base:.2} dB) by > 2.5 dB"
        );
        assert!(
            (snr4_gpu - snr4_cpu).abs() < 0.15,
            "Metal 4D-256 full-768 LDLQ ({snr4_gpu:.2} dB) should match CPU ({snr4_cpu:.2} dB)"
        );

        // 8D-256 full 768x768 cross-chunk Sigma_lat LDLQ + per-expert diag LDLQ parity
        let (l8, inv8) = cal.build_w1_full_ldlq_factors(0, 8, ABSVQ_W1_SIGMA_DAMP);
        let (gpu8_q, gpu8_s, _) = packer
            .encode_w1_full_ldlq_slab(&q, &s, &l8, &inv8, n_rows, k, MoeMatrixFormat::AbsVq8d256)
            .expect("gpu 8d full ldlq");
        let (cpu8_q, cpu8_s) =
            quantize_mxfp4_slab_to_absvq8d256_ldlq_full(&q, &s, &l8, &inv8, n_rows, k);
        let (base8_q, base8_s, _) = packer
            .encode_slab(&q, &s, n_rows, k, MoeMatrixFormat::AbsVq8d256, 8)
            .expect("gpu 8d base");
        let dq8 = |pq: &[u8], ps: &[u8]| -> Vec<f32> {
            let scs: Vec<f16> = ps
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| f16::from_le_bytes(c))
                .collect();
            let rb = (k / 256) * 64;
            let mut out = Vec::with_capacity(n_rows * k);
            for r in 0..n_rows {
                let codes: Vec<u16> = pq[r * rb..(r + 1) * rb]
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&c| u16::from_le_bytes(c))
                    .collect();
                out.extend_from_slice(&dequant_row_absvq256(
                    &codes,
                    &scs[r * (k >> 8)..(r + 1) * (k >> 8)],
                    ABSVQ_256_CB,
                    8,
                ));
            }
            out
        };
        let snr8_base = quad_h(&dq8(&base8_q, &base8_s));
        let snr8_cpu = quad_h(&dq8(&cpu8_q, &cpu8_s));
        let snr8_gpu = quad_h(&dq8(&gpu8_q, &gpu8_s));
        assert!(
            snr8_gpu > snr8_base + 2.0,
            "Metal 8D-256 shared LDLQ ({snr8_gpu:.2} dB) should beat unweighted ({snr8_base:.2} dB) by > 2 dB"
        );
        assert!(
            (snr8_gpu - snr8_cpu).abs() < 0.15,
            "Metal 8D-256 shared LDLQ ({snr8_gpu:.2} dB) should match CPU ({snr8_cpu:.2} dB)"
        );

        let (gpu8d_q, gpu8d_s, _) = packer
            .encode_w2_ldlq_slab(
                &q,
                &s,
                &d_aniso,
                n_exp,
                rows_per_exp,
                k,
                ABSVQ_W2_GH_DAMP,
                MoeMatrixFormat::AbsVq8d256,
            )
            .expect("gpu 8d diag ldlq");
        let (cpu8d_q, cpu8d_s) = quantize_mxfp4_slab_to_absvq8d256_ldlq_diag(
            &q,
            &s,
            &d_aniso,
            n_exp,
            rows_per_exp,
            k,
            ABSVQ_W2_GH_DAMP,
        );
        let h_sqnr8 = |pq: &[u8], ps: &[u8]| -> f32 {
            let all = dq8(pq, ps);
            let mut sig = 0.0f64;
            let mut nse = 0.0f64;
            for r in 0..n_rows {
                let e = r / rows_per_exp;
                for c in 0..k {
                    let a = f64::from(ref_f32[r * k + c]);
                    let b = f64::from(all[r * k + c]);
                    let w = f64::from(d_aniso[e * k + c]);
                    sig += a * a * w;
                    nse += (a - b) * (a - b) * w;
                }
            }
            (10.0 * (sig / nse).log10()) as f32
        };
        let snr8d_base = h_sqnr8(&base8_q, &base8_s);
        let snr8d_cpu = h_sqnr8(&cpu8d_q, &cpu8d_s);
        let snr8d_gpu = h_sqnr8(&gpu8d_q, &gpu8d_s);
        assert!(
            snr8d_gpu > snr8d_base + 1.5,
            "Metal 8D-256 diag LDLQ ({snr8d_gpu:.2} dB) should beat unweighted ({snr8d_base:.2} dB) by > 1.5 dB"
        );
        assert!(
            (snr8d_gpu - snr8d_cpu).abs() < 0.15,
            "Metal 8D-256 diag LDLQ ({snr8d_gpu:.2} dB) should match CPU ({snr8d_cpu:.2} dB)"
        );
    }
}
