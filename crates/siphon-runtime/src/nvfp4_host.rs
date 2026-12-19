//! Host-side ModelOpt NVFP4 & BF16 parsing and bit-exact CPU dequantization helpers shared
//! across CUDA and Metal runtimes.

use anyhow::{Context as _, Result, ensure};
use half::bf16;
use safetensors::Dtype;
use siphon::Checkpoint;

/// E2M1 FP4 magnitude lookup table (indices `0..8` positive, `8..16` negative).
pub const E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// Converts an IEEE-style FP8 E4M3 byte (finite values) to `f32`.
#[must_use]
#[inline]
pub fn fp8_e4m3_to_f32(b: u8) -> f32 {
    let sign = (u32::from(b) & 0x80) << 24;
    let exp4 = (u32::from(b) >> 3) & 0xF;
    let mant = u32::from(b) & 0x7;
    if exp4 == 0 {
        let mag = (mant as f32) * 0.001_953_125;
        if sign != 0 { -mag } else { mag }
    } else {
        f32::from_bits(sign | ((exp4 + 120) << 23) | (mant << 20))
    }
}

/// Converts raw little-endian BF16 bit pattern to `f32`.
#[must_use]
#[inline]
pub const fn bf16_bits_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// Borrowed raw slices for a ModelOpt NVFP4 linear/embedding tensor from a [`Checkpoint`].
pub struct Nvfp4RawSlices<'a> {
    /// Packed E2M1 nibbles `[out_dim, in_dim / 2]` (`U8`).
    pub weight: &'a [u8],
    /// Block-16 E4M3 scales `[out_dim, in_dim / 16]` (`F8_E4M3` or `U8`).
    pub scale: &'a [u8],
    /// Per-tensor FP32 global scale (`weight_scale_2`).
    pub gs2: f32,
}

/// Validates and borrows the `(weight, weight_scale, weight_scale_2)` slices of a ModelOpt
/// NVFP4 tensor `[out_dim, in_dim]` from `ckpt`.
pub fn parse_nvfp4_slices<'a>(
    ckpt: &'a Checkpoint,
    prefix: &str,
    out_dim: usize,
    in_dim: usize,
) -> Result<Nvfp4RawSlices<'a>> {
    ensure!(
        in_dim.is_multiple_of(16),
        "NVFP4 `{prefix}` in_dim ({in_dim}) must be a multiple of 16"
    );
    let weight_name = format!("{prefix}.weight");
    let scale_name = format!("{prefix}.weight_scale");
    let global_scale_name = format!("{prefix}.weight_scale_2");

    let weight_entry = ckpt
        .get(&weight_name)
        .with_context(|| format!("missing `{weight_name}`"))?;
    let scale_entry = ckpt
        .get(&scale_name)
        .with_context(|| format!("missing `{scale_name}`"))?;
    let global_scale_entry = ckpt
        .get(&global_scale_name)
        .with_context(|| format!("missing `{global_scale_name}`"))?;

    ensure!(
        weight_entry.dtype == Dtype::U8 && weight_entry.shape == [out_dim, in_dim / 2],
        "unexpected weight `{weight_name}`: {:?} {:?}",
        weight_entry.dtype,
        weight_entry.shape
    );
    ensure!(
        (scale_entry.dtype == Dtype::F8_E4M3 || scale_entry.dtype == Dtype::U8)
            && scale_entry.shape == [out_dim, in_dim / 16],
        "unexpected scale `{scale_name}`: {:?} {:?}",
        scale_entry.dtype,
        scale_entry.shape
    );
    let global_scale_bytes = ckpt.bytes(global_scale_entry);
    ensure!(
        global_scale_entry.dtype == Dtype::F32 && global_scale_bytes.len() == 4,
        "unexpected `{global_scale_name}`: {:?} ({} bytes)",
        global_scale_entry.dtype,
        global_scale_bytes.len()
    );
    let gs2 = f32::from_le_bytes(global_scale_bytes.try_into().expect("4 bytes"));

    Ok(Nvfp4RawSlices {
        weight: ckpt.bytes(weight_entry),
        scale: ckpt.bytes(scale_entry),
        gs2,
    })
}

/// Validates and borrows raw little-endian bytes for a BF16 tensor with exact `expected_shape`.
pub fn parse_bf16_bytes<'a>(
    ckpt: &'a Checkpoint,
    name: &str,
    expected_shape: &[usize],
) -> Result<&'a [u8]> {
    let entry = ckpt
        .get(name)
        .with_context(|| format!("missing tensor `{name}`"))?;
    ensure!(
        entry.dtype == Dtype::BF16,
        "expected BF16 for `{name}`, got {:?}",
        entry.dtype
    );
    ensure!(
        entry.shape == expected_shape,
        "shape mismatch for `{name}`: got {:?}, expected {expected_shape:?}",
        entry.shape
    );
    Ok(ckpt.bytes(entry))
}

/// Loads a BF16 tensor into host `Vec<u16>` (raw little-endian BF16 bit patterns).
pub fn parse_bf16_u16(ckpt: &Checkpoint, name: &str, expected_shape: &[usize]) -> Result<Vec<u16>> {
    let bytes = parse_bf16_bytes(ckpt, name, expected_shape)?;
    Ok(bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| u16::from_le_bytes(*c))
        .collect())
}

/// Host-resident ModelOpt NVFP4 embedding table (`0 B` GPU VRAM).
///
/// Dequantizes only the requested token rows on CPU, matching `laminar_embed_nvfp4_bf16` bit-for-bit.
pub struct HostNvfp4Table {
    w_u8: Vec<u8>,
    sc_u8: Vec<u8>,
    gs2: f32,
    vocab_size: usize,
    hidden_size: usize,
}

impl HostNvfp4Table {
    /// Loads a `[vocab_size, hidden_size]` ModelOpt NVFP4 table from `ckpt` into host RAM.
    pub fn load(
        ckpt: &Checkpoint,
        prefix: &str,
        vocab_size: usize,
        hidden_size: usize,
    ) -> Result<Self> {
        let raw = parse_nvfp4_slices(ckpt, prefix, vocab_size, hidden_size)?;
        Ok(Self {
            w_u8: raw.weight.to_vec(),
            sc_u8: raw.scale.to_vec(),
            gs2: raw.gs2,
            vocab_size,
            hidden_size,
        })
    }

    /// Total host RAM bytes occupied by packed weights and block scales.
    #[must_use]
    pub const fn host_byte_len(&self) -> usize {
        self.w_u8.len() + self.sc_u8.len()
    }

    /// Dequantizes `tokens` into packed little-endian BF16 bytes (`tokens.len() * hidden_size * 2`),
    /// optionally applying weightless RMSNorm (`apply_norm`) with `eps`.
    pub fn dequant_rows_to_bf16_bytes(
        &self,
        tokens: &[u32],
        apply_norm: bool,
        eps: f32,
        out_bytes: &mut [u8],
    ) -> Result<()> {
        let h = self.hidden_size;
        let half_h = h / 2;
        let n_blk = h / 16;
        let row_bytes = h * 2;
        ensure!(
            out_bytes.len() >= tokens.len() * row_bytes,
            "embed staging buffer too small ({} < {})",
            out_bytes.len(),
            tokens.len() * row_bytes
        );

        for (row_idx, &tok) in tokens.iter().enumerate() {
            let dst_off = row_idx * row_bytes;
            if row_idx > 0 && tok == tokens[row_idx - 1] {
                let prev_off = (row_idx - 1) * row_bytes;
                out_bytes.copy_within(prev_off..prev_off + row_bytes, dst_off);
                continue;
            }
            let tok_usize = tok as usize;
            ensure!(
                tok_usize < self.vocab_size,
                "token id {tok} out of range for vocab_size {}",
                self.vocab_size
            );
            let w_row = &self.w_u8[tok_usize * half_h..(tok_usize + 1) * half_h];
            let s_row = &self.sc_u8[tok_usize * n_blk..(tok_usize + 1) * n_blk];
            let dst_row = &mut out_bytes[dst_off..dst_off + row_bytes];

            let mut ss = 0.0_f32;
            for (blk, &sc_byte) in s_row.iter().enumerate() {
                let sc = fp8_e4m3_to_f32(sc_byte) * self.gs2;
                let w_blk = &w_row[blk * 8..(blk + 1) * 8];
                let out_blk = &mut dst_row[blk * 32..(blk + 1) * 32];
                for (j, &byte) in w_blk.iter().enumerate() {
                    let v0 = E2M1_LUT[usize::from(byte & 0xF)] * sc;
                    let v1 = E2M1_LUT[usize::from((byte >> 4) & 0xF)] * sc;
                    let b0 = bf16::from_f32(v0).to_le_bytes();
                    let b1 = bf16::from_f32(v1).to_le_bytes();
                    let off = j * 4;
                    out_blk[off] = b0[0];
                    out_blk[off + 1] = b0[1];
                    out_blk[off + 2] = b1[0];
                    out_blk[off + 3] = b1[1];
                    if apply_norm {
                        ss = v0.mul_add(v0, ss);
                        ss = v1.mul_add(v1, ss);
                    }
                }
            }
            if apply_norm {
                let inv = 1.0_f32 / (ss / h as f32 + eps).sqrt();
                for chunk in dst_row.as_chunks_mut::<2>().0 {
                    let bits = u16::from_le_bytes(*chunk);
                    *chunk = bf16::from_f32(bf16_bits_to_f32(bits) * inv).to_le_bytes();
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fp8_e4m3_basic_values() {
        assert_eq!(fp8_e4m3_to_f32(0x00), 0.0);
        assert_eq!(fp8_e4m3_to_f32(0x38), 1.0);
        assert_eq!(fp8_e4m3_to_f32(0x40), 2.0);
        assert_eq!(fp8_e4m3_to_f32(0xB8), -1.0);
        assert!((fp8_e4m3_to_f32(0x01) - 0.001_953_125).abs() < 1e-12);
    }

    #[test]
    fn host_nvfp4_table_dequant_and_norm() {
        // 1 row of 16 elements: nibbles 2 (1.0) and 4 (2.0), scale = 1.0 (0x38), gs2 = 2.0
        let tbl = HostNvfp4Table {
            w_u8: vec![0x42; 8],
            sc_u8: vec![0x38],
            gs2: 2.0,
            vocab_size: 1,
            hidden_size: 16,
        };
        let mut out = vec![0u8; 32];
        tbl.dequant_rows_to_bf16_bytes(&[0], false, 1e-5, &mut out)
            .unwrap();
        let vals: Vec<f32> = out
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| bf16_bits_to_f32(u16::from_le_bytes(*c)))
            .collect();
        for j in 0..8 {
            assert_eq!(vals[2 * j], 2.0);
            assert_eq!(vals[2 * j + 1], 4.0);
        }
    }
}
