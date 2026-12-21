//! Deserializer for Laminar WebGPU Q4_0 / Q8_0 sharded model manifests (`webgpu/manifest.json`).

use serde::Deserialize;
use std::collections::HashMap;

#[derive(Debug, Clone, Deserialize)]
pub struct ModelConfig {
    pub vocab_size: usize,
    pub seq_len: usize,
    pub n_layer: usize,
    pub n_head: usize,
    pub n_kv_head: usize,
    pub n_embd: usize,
    pub mlp_hidden: usize,
    pub rope_base: f32,
    pub rms_eps: f32,
    pub tie_weights: bool,
    pub use_qk_norm: bool,
    pub use_attn_gate: bool,
    pub use_branch_scale: bool,
    pub use_value_residual: bool,
    pub use_x0_skip: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ShardMeta {
    pub file: String,
    #[serde(rename = "byteLength")]
    pub byte_length: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TensorEntry {
    pub shard: usize,
    #[serde(rename = "byteOffset")]
    pub byte_offset: usize,
    #[serde(rename = "byteLength")]
    pub byte_length: usize,
    pub shape: Vec<usize>,
    pub dtype: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Manifest {
    pub format: String,
    pub group_size: usize,
    pub config: ModelConfig,
    #[serde(rename = "totalBytes")]
    pub total_bytes: usize,
    pub shards: Vec<ShardMeta>,
    pub tensors: HashMap<String, TensorEntry>,
}

impl Manifest {
    pub fn tensor(&self, name: &str) -> Result<&TensorEntry, String> {
        self.tensors
            .get(name)
            .ok_or_else(|| format!("missing tensor `{name}` in manifest"))
    }

    pub fn u32_offset(&self, name: &str) -> Result<(usize, u32), String> {
        let t = self.tensor(name)?;
        Ok((t.shard, (t.byte_offset / 4) as u32))
    }

    pub fn f32_slice<'a>(&self, shards: &'a [Vec<u8>], name: &str) -> Result<&'a [f32], String> {
        let t = self.tensor(name)?;
        let bytes = &shards[t.shard][t.byte_offset..t.byte_offset + t.byte_length];
        Ok(bytemuck::cast_slice(bytes))
    }

    pub fn f32_scalar(&self, shards: &[Vec<u8>], name: &str) -> Result<f32, String> {
        let s = self.f32_slice(shards, name)?;
        s.first()
            .copied()
            .ok_or_else(|| format!("empty scalar `{name}`"))
    }
}
