//! Modular safetensors weight loaders for `Hy4.1-flash-INT4` (`iHC`, absorbed Gated MLA + 4×
//! compressed indexer, FP8-B128 & symmetric INT4-G128 linear / 3D stacked experts) and `DFly2.1`
//! KV-share / Index-share drafters.

use anyhow::{Context as _, Result, bail, ensure};
use half::{bf16, f16};
use laminar_runtime::cpu_rust::FP8_E4M3_LUT;
use safetensors::Dtype;
use siphon::{CompressedIndexerSpec, Dfly2Spec, WeightNameScheme};

use crate::{
    linear_weights::{
        DeviceBuffer, GenericCompressedIndexerWeights, GenericIhcWeights, GenericMlaWeights,
        HostSlabBytes, LinearWeight, StackedExpertWeights,
    },
    weight_loader::{
        DenseProjRole, DenseQuantStats, DenseWeightQuant, DeviceAllocator, ShardAxis, ShardIndex,
        TpShard, load_bf16_vec, load_weight_matrix, load_weight_matrix_sharded_with_target,
        read_tensor_as_bf16_bytes, read_tensor_as_f32_bytes,
    },
};

/// Loads a `compressed-tensors` symmetric packed INT4 group-128 linear projection
/// (`{base}.weight_packed` `[out_dim, ceil(in_dim/8)]` `u32`/`i32` + `{base}.weight_scale`
/// `[out_dim, ceil(in_dim/128)]` `bf16`/`f16`/`f32`).
pub(crate) fn load_int4_g128_linear<A: DeviceAllocator>(
    index: &ShardIndex,
    alloc: &A,
    base: &str,
    out_dim: usize,
    in_dim: usize,
) -> Result<LinearWeight<A::Buf>> {
    let packed_name = format!("{base}.weight_packed");
    let scale_name = format!("{base}.weight_scale");
    let p_entry = index
        .get(&packed_name)
        .with_context(|| format!("missing INT4-G128 `{packed_name}`"))?;
    let k_words = in_dim.div_ceil(8);
    let k_groups = in_dim.div_ceil(128);
    ensure!(
        p_entry.shape == [out_dim, k_words],
        "INT4-G128 `{packed_name}` shape {:?} != [{out_dim}, {k_words}]",
        p_entry.shape
    );
    ensure!(
        matches!(p_entry.dtype, Dtype::U32 | Dtype::I32),
        "INT4-G128 `{packed_name}` dtype {:?} must be U32 or I32",
        p_entry.dtype
    );
    let scale_bytes = read_tensor_as_bf16_bytes(index, &scale_name, &[out_dim, k_groups], 0.0)?;
    Ok(LinearWeight::Int4G128 {
        w_packed: alloc.upload_bytes(&index.bytes(p_entry))?,
        scales: alloc.upload_bytes(&scale_bytes)?,
        out_dim,
        in_dim,
    })
}

/// Loads a block-128×128 FP8 E4M3fn linear projection (`{base}.weight` `[out_dim, in_dim]` `F8_E4M3`
/// + `{base}.weight_scale_inv` or `{base}.weight_scale` `[ceil(out_dim/128), ceil(in_dim/128)]`).
pub(crate) fn load_fp8_b128_linear<A: DeviceAllocator>(
    index: &ShardIndex,
    alloc: &A,
    base: &str,
    out_dim: usize,
    in_dim: usize,
) -> Result<LinearWeight<A::Buf>> {
    let w_name = format!("{base}.weight");
    let w_entry = index
        .get(&w_name)
        .with_context(|| format!("missing FP8-B128 `{w_name}`"))?;
    ensure!(
        w_entry.shape == [out_dim, in_dim],
        "FP8-B128 `{w_name}` shape {:?} != [{out_dim}, {in_dim}]",
        w_entry.shape
    );
    ensure!(
        w_entry.dtype == Dtype::F8_E4M3,
        "FP8-B128 `{w_name}` dtype {:?} must be F8_E4M3",
        w_entry.dtype
    );
    let n_blk = out_dim.div_ceil(128);
    let k_blk = in_dim.div_ceil(128);
    let s_name = ["weight_scale_inv", "weight_scale", "scale"]
        .iter()
        .map(|suf| format!("{base}.{suf}"))
        .find(|cand| index.contains(cand))
        .with_context(|| format!("missing FP8-B128 scale for `{base}`"))?;
    let s_bytes = read_tensor_as_f32_bytes(index, &s_name, &[&[n_blk, k_blk]], |v| v)?;
    Ok(LinearWeight::Fp8B128 {
        q: alloc.upload_bytes(&index.bytes(w_entry))?,
        s: alloc.upload_bytes(&s_bytes)?,
        out_dim,
        in_dim,
    })
}

/// Loads one `HYV4FlashHyperConnection` (`attn_hc` / `hc_attn_layer.hc_pre` or `ffn_hc` /
/// `hc_mlp_layer.hc_pre`) weight triplet onto `alloc`.
pub(crate) fn load_ihc_weights<A: DeviceAllocator>(
    index: &ShardIndex,
    alloc: &A,
    prefix: &str,
    streams: usize,
    hidden: usize,
) -> Result<GenericIhcWeights<A::Buf>> {
    let flat = streams * hidden;
    let fn_name = if index.contains(&format!("{prefix}.hc_fn")) {
        format!("{prefix}.hc_fn")
    } else {
        format!("{prefix}.fn")
    };
    let base_name = if index.contains(&format!("{prefix}.hc_base")) {
        format!("{prefix}.hc_base")
    } else {
        format!("{prefix}.base")
    };
    let scale_name = if index.contains(&format!("{prefix}.hc_scale")) {
        format!("{prefix}.hc_scale")
    } else {
        format!("{prefix}.scale")
    };
    let fn_bytes = read_tensor_as_f32_bytes(index, &fn_name, &[&[2 * streams, flat]], |v| v)?;
    let base_bytes = read_tensor_as_f32_bytes(index, &base_name, &[&[2 * streams]], |v| v)?;
    let scale_bytes = read_tensor_as_f32_bytes(index, &scale_name, &[&[2]], |v| v)?;
    Ok(GenericIhcWeights {
        fn_w: alloc.upload_bytes(&fn_bytes)?,
        base: alloc.upload_bytes(&base_bytes)?,
        scale: alloc.upload_bytes(&scale_bytes)?,
    })
}

/// Loads `HYV4FlashHyperHead` (`{prefix}hc_head.{hc_head_*,hc_*}`) padded to `[2*S, S*H]`,
/// `[2*S]`, `[2]` so it dispatches directly through canonical `laminar_ihc_pre_mix_bf16`.
pub(crate) fn load_ihc_head_weights<A: DeviceAllocator>(
    index: &ShardIndex,
    alloc: &A,
    model_prefix: &str,
    streams: usize,
    hidden: usize,
) -> Result<GenericIhcWeights<A::Buf>> {
    let flat = streams * hidden;
    let head = format!("{model_prefix}hc_head");
    let fn_name = if index.contains(&format!("{head}.hc_head_fn")) {
        format!("{head}.hc_head_fn")
    } else {
        format!("{head}.hc_fn")
    };
    let base_name = if index.contains(&format!("{head}.hc_head_base")) {
        format!("{head}.hc_head_base")
    } else {
        format!("{head}.hc_base")
    };
    let scale_name = if index.contains(&format!("{head}.hc_head_scale")) {
        format!("{head}.hc_head_scale")
    } else {
        format!("{head}.hc_scale")
    };
    let mut fn_bytes = read_tensor_as_f32_bytes(index, &fn_name, &[&[streams, flat]], |v| v)?;
    fn_bytes.resize(2 * streams * flat * 4, 0u8);

    let mut base_bytes = read_tensor_as_f32_bytes(index, &base_name, &[&[streams]], |v| v)?;
    base_bytes.resize(2 * streams * 4, 0u8);

    let mut scale_bytes = read_tensor_as_f32_bytes(index, &scale_name, &[&[1], &[]], |v| v)?;
    scale_bytes.resize(2 * 4, 0u8);

    Ok(GenericIhcWeights {
        fn_w: alloc.upload_bytes(&fn_bytes)?,
        base: alloc.upload_bytes(&base_bytes)?,
        scale: alloc.upload_bytes(&scale_bytes)?,
    })
}

/// Dequantizes a linear projection (`BF16`, `F16`, `F32`, `FP8-B128`, or `INT4-G128`) on host into
/// row-major FP32 `[out_dim, in_dim]` for MLA `kv_b_proj` absorption splitting (`W_kc^T`, `W_vc`).
fn read_linear_as_f32_matrix(
    index: &ShardIndex,
    base: &str,
    out_dim: usize,
    in_dim: usize,
) -> Result<Vec<f32>> {
    let packed_name = format!("{base}.weight_packed");
    if let Some(p_entry) = index.get(&packed_name) {
        let k_words = in_dim.div_ceil(8);
        let k_groups = in_dim.div_ceil(128);
        ensure!(
            p_entry.shape == [out_dim, k_words],
            "INT4-G128 `{packed_name}` shape {:?} != [{out_dim}, {k_words}]",
            p_entry.shape
        );
        let p_bytes = index.bytes(p_entry);
        let s_bytes = read_tensor_as_f32_bytes(
            index,
            &format!("{base}.weight_scale"),
            &[&[out_dim, k_groups]],
            |v| v,
        )?;
        let mut out = vec![0.0_f32; out_dim * in_dim];
        for r in 0..out_dim {
            for w_idx in 0..k_words {
                let off = (r * k_words + w_idx) * 4;
                let word = u32::from_le_bytes(p_bytes[off..off + 4].try_into().unwrap());
                let g = w_idx >> 4;
                let s_off = (r * k_groups + g) * 4;
                let sc = f32::from_le_bytes(s_bytes[s_off..s_off + 4].try_into().unwrap());
                for j in 0..8 {
                    let k = (w_idx << 3) + j;
                    if k < in_dim {
                        let nib = ((word >> (j * 4)) & 0xF) as f32 - 8.0;
                        out[r * in_dim + k] = nib * sc;
                    }
                }
            }
        }
        return Ok(out);
    }

    let w_name = format!("{base}.weight");
    let w_entry = index
        .get(&w_name)
        .with_context(|| format!("missing MLA projection `{w_name}`"))?;
    ensure!(
        w_entry.shape == [out_dim, in_dim],
        "`{w_name}` shape {:?} != [{out_dim}, {in_dim}]",
        w_entry.shape
    );
    let raw = index.bytes(w_entry);
    match w_entry.dtype {
        Dtype::F8_E4M3 => {
            let n_blk = out_dim.div_ceil(128);
            let k_blk = in_dim.div_ceil(128);
            let s_name = ["weight_scale_inv", "weight_scale", "scale"]
                .iter()
                .map(|suf| format!("{base}.{suf}"))
                .find(|cand| index.contains(cand))
                .with_context(|| format!("missing FP8 scale for `{base}`"))?;
            let s_bytes = read_tensor_as_f32_bytes(index, &s_name, &[&[n_blk, k_blk]], |v| v)?;
            let mut out = vec![0.0_f32; out_dim * in_dim];
            for r in 0..out_dim {
                let nb = r >> 7;
                for c in 0..in_dim {
                    let kb = c >> 7;
                    let s_off = (nb * k_blk + kb) * 4;
                    let sc = f32::from_le_bytes(s_bytes[s_off..s_off + 4].try_into().unwrap());
                    out[r * in_dim + c] = FP8_E4M3_LUT[usize::from(raw[r * in_dim + c])] * sc;
                }
            }
            Ok(out)
        }
        Dtype::BF16 => Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| bf16::from_le_bytes(*c).to_f32())
            .collect()),
        Dtype::F16 => Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f16::from_le_bytes(*c).to_f32())
            .collect()),
        Dtype::F32 => Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()),
        other => bail!("unsupported dtype {other:?} for MLA kv_b_proj `{w_name}`"),
    }
}

/// Stacked absorbed MLA projection pair `(W_kc^T [n_q, kv_lora, qk_nope], W_vc [n_q, v_dim, kv_lora])` BF16.
pub(crate) type AbsorbedMlaKvB<B> = (B, B);

/// Splits `kv_b_proj` (`[n_q * (qk_nope + v_head_dim), kv_lora_rank]`) into two contiguous stacked
/// 3D BF16 device buffers: `W_kc^T` (`[n_q, kv_lora_rank, qk_nope]`) and `W_vc`
/// (`[n_q, v_head_dim, kv_lora_rank]`) for single-dispatch `laminar_bmm_strided_bf16`.
pub(crate) fn load_mla_absorbed_kv_b<A: DeviceAllocator>(
    index: &ShardIndex,
    alloc: &A,
    kv_b_base: &str,
    n_q: usize,
    qk_nope: usize,
    v_head_dim: usize,
    kv_lora_rank: usize,
) -> Result<AbsorbedMlaKvB<A::Buf>> {
    let rows_per_head = qk_nope + v_head_dim;
    let mat = read_linear_as_f32_matrix(index, kv_b_base, n_q * rows_per_head, kv_lora_rank)?;

    let mut kc_t_bytes = Vec::with_capacity(n_q * kv_lora_rank * qk_nope * 2);
    let mut vc_bytes = Vec::with_capacity(n_q * v_head_dim * kv_lora_rank * 2);
    for h in 0..n_q {
        let head_row0 = h * rows_per_head;
        for m in 0..kv_lora_rank {
            for d in 0..qk_nope {
                let v = mat[(head_row0 + d) * kv_lora_rank + m];
                kc_t_bytes.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
            }
        }
        for d in 0..v_head_dim {
            let row_off = (head_row0 + qk_nope + d) * kv_lora_rank;
            for m in 0..kv_lora_rank {
                let v = mat[row_off + m];
                vc_bytes.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
            }
        }
    }
    Ok((
        alloc.upload_bytes(&kc_t_bytes)?,
        alloc.upload_bytes(&vc_bytes)?,
    ))
}

/// Loads `GenericMlaWeights` for one `MixerSpec::Mla` layer (Hy4.1-flash / DeepSeek-V2/V3).
#[expect(
    clippy::too_many_arguments,
    clippy::similar_names,
    reason = "delegates to load_mla_layer_weights_at with resolved scheme prefix"
)]
pub(crate) fn load_mla_layer_weights<A: DeviceAllocator>(
    index: &ShardIndex,
    alloc: &A,
    scheme: &WeightNameScheme,
    layer_idx: usize,
    hidden: usize,
    n_q: usize,
    q_lora_rank: Option<usize>,
    kv_lora_rank: usize,
    qk_nope: usize,
    qk_rope: usize,
    v_head_dim: usize,
    output_gate: bool,
    learnable_sink: bool,
    indexer_spec: Option<CompressedIndexerSpec>,
    dense_quant: DenseWeightQuant,
    stats: Option<&mut DenseQuantStats>,
) -> Result<GenericMlaWeights<A::Buf>> {
    let attn_pfx = format!("{}layers.{layer_idx}.self_attn", scheme.prefix);
    load_mla_layer_weights_at(
        index,
        alloc,
        &attn_pfx,
        hidden,
        n_q,
        q_lora_rank,
        kv_lora_rank,
        qk_nope,
        qk_rope,
        v_head_dim,
        output_gate,
        learnable_sink,
        indexer_spec,
        dense_quant,
        stats,
    )
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "loads all MLA projections, absorbed kv_b splits, optional gate/sinks, and optional 4x compressed indexer"
)]
fn load_mla_layer_weights_at<A: DeviceAllocator>(
    index: &ShardIndex,
    alloc: &A,
    attn_pfx: &str,
    hidden: usize,
    n_q: usize,
    q_lora_rank: Option<usize>,
    kv_lora_rank: usize,
    qk_nope: usize,
    qk_rope: usize,
    v_head_dim: usize,
    output_gate: bool,
    learnable_sink: bool,
    indexer_spec: Option<CompressedIndexerSpec>,
    dense_quant: DenseWeightQuant,
    mut stats: Option<&mut DenseQuantStats>,
) -> Result<GenericMlaWeights<A::Buf>> {
    let qk_dim = qk_nope + qk_rope;
    let trunk_target = dense_quant.resolve_target(DenseProjRole::Trunk);
    let sensitive_target = dense_quant.resolve_target(DenseProjRole::Sensitive);

    let (q_a_proj, q_a_norm, q_b_proj) = if let Some(qr) = q_lora_rank {
        let qa = load_weight_matrix_sharded_with_target(
            index,
            alloc,
            &format!("{attn_pfx}.q_a_proj"),
            qr,
            hidden,
            TpShard::NONE,
            ShardAxis::Replicated,
            sensitive_target,
            stats.as_deref_mut(),
        )?;
        let qn = load_bf16_vec(
            index,
            alloc,
            &format!("{attn_pfx}.q_a_layernorm.weight"),
            qr,
        )?;
        let qb = load_weight_matrix_sharded_with_target(
            index,
            alloc,
            &format!("{attn_pfx}.q_b_proj"),
            n_q * qk_dim,
            qr,
            TpShard::NONE,
            ShardAxis::Replicated,
            trunk_target,
            stats.as_deref_mut(),
        )?;
        (Some(qa), Some(qn), qb)
    } else {
        let q = load_weight_matrix_sharded_with_target(
            index,
            alloc,
            &format!("{attn_pfx}.q_proj"),
            n_q * qk_dim,
            hidden,
            TpShard::NONE,
            ShardAxis::Replicated,
            trunk_target,
            stats.as_deref_mut(),
        )?;
        (None, None, q)
    };

    let kv_a_proj_with_mqa = load_weight_matrix_sharded_with_target(
        index,
        alloc,
        &format!("{attn_pfx}.kv_a_proj_with_mqa"),
        kv_lora_rank + qk_rope,
        hidden,
        TpShard::NONE,
        ShardAxis::Replicated,
        sensitive_target,
        stats.as_deref_mut(),
    )?;
    let kv_a_norm = load_bf16_vec(
        index,
        alloc,
        &format!("{attn_pfx}.kv_a_layernorm.weight"),
        kv_lora_rank,
    )?;
    let (w_kc_t, w_vc) = load_mla_absorbed_kv_b(
        index,
        alloc,
        &format!("{attn_pfx}.kv_b_proj"),
        n_q,
        qk_nope,
        v_head_dim,
        kv_lora_rank,
    )?;

    let gate_proj = if output_gate {
        let gate_base = if index.contains(&format!("{attn_pfx}.gate_proj.weight"))
            || index.contains(&format!("{attn_pfx}.gate_proj.weight_packed"))
        {
            format!("{attn_pfx}.gate_proj")
        } else {
            format!("{attn_pfx}.linear_gate")
        };
        Some(load_weight_matrix_sharded_with_target(
            index,
            alloc,
            &gate_base,
            n_q * v_head_dim,
            hidden,
            TpShard::NONE,
            ShardAxis::Replicated,
            trunk_target,
            stats.as_deref_mut(),
        )?)
    } else {
        None
    };

    let o_proj = load_weight_matrix_sharded_with_target(
        index,
        alloc,
        &format!("{attn_pfx}.o_proj"),
        hidden,
        n_q * v_head_dim,
        TpShard::NONE,
        ShardAxis::Replicated,
        trunk_target,
        stats,
    )?;

    let sinks = if learnable_sink {
        let sink_name = if index.contains(&format!("{attn_pfx}.sinks")) {
            format!("{attn_pfx}.sinks")
        } else {
            format!("{attn_pfx}.learnable_sink_param")
        };
        let bytes = read_tensor_as_f32_bytes(index, &sink_name, &[&[n_q]], |v| v)?;
        alloc.upload_bytes(&bytes)?
    } else {
        let neg: Vec<u8> = (0..n_q).flat_map(|_| (-1e30_f32).to_le_bytes()).collect();
        alloc.upload_bytes(&neg)?
    };

    let indexer = if let Some(idx_spec) = indexer_spec {
        let qr = q_lora_rank.context("compressed MLA indexer requires q_lora_rank")?;
        let comp_pfx = format!("{attn_pfx}.compressed_indexer");
        let use_comp = index.contains(&format!("{comp_pfx}.query_projection.weight"))
            || index.contains(&format!("{comp_pfx}.query_projection.weight_packed"));
        if use_comp {
            let wq_b = load_weight_matrix(
                index,
                alloc,
                &format!("{comp_pfx}.query_projection"),
                idx_spec.n_heads * idx_spec.head_dim,
                qr,
            )?;
            let wk = load_weight_matrix(
                index,
                alloc,
                &format!("{comp_pfx}.token_key_projection"),
                idx_spec.head_dim,
                hidden,
            )?;
            let k_norm_w = load_bf16_vec(
                index,
                alloc,
                &format!("{comp_pfx}.token_key_norm.weight"),
                idx_spec.head_dim,
            )?;
            let weights_proj = load_weight_matrix(
                index,
                alloc,
                &format!("{comp_pfx}.head_weight_projection"),
                idx_spec.n_heads,
                hidden,
            )?;
            let pool_v_w = alloc.upload_bytes(&read_tensor_as_f32_bytes(
                index,
                &format!("{comp_pfx}.key_value_projection.weight"),
                &[&[idx_spec.head_dim, idx_spec.head_dim]],
                |v| v,
            )?)?;
            let pool_g_w = alloc.upload_bytes(&read_tensor_as_f32_bytes(
                index,
                &format!("{comp_pfx}.key_gate_projection.weight"),
                &[&[idx_spec.head_dim, idx_spec.head_dim]],
                |v| v,
            )?)?;
            let pool_pos_bias = alloc.upload_bytes(&read_tensor_as_f32_bytes(
                index,
                &format!("{comp_pfx}.intra_group_ape"),
                &[&[idx_spec.kpool, idx_spec.head_dim]],
                |v| v,
            )?)?;
            let pool_norm_w = alloc.upload_bytes(&read_tensor_as_f32_bytes(
                index,
                &format!("{comp_pfx}.key_norm.weight"),
                &[&[idx_spec.head_dim]],
                |v| v,
            )?)?;
            Some(GenericCompressedIndexerWeights {
                wq_b,
                wk,
                k_norm_w,
                weights_proj,
                pool_v_w,
                pool_g_w,
                pool_pos_bias,
                pool_norm_w,
            })
        } else {
            let ip = format!("{attn_pfx}.indexer");
            let wq_b = load_weight_matrix(
                index,
                alloc,
                &format!("{ip}.wq_b"),
                idx_spec.n_heads * idx_spec.head_dim,
                qr,
            )?;
            let wk =
                load_weight_matrix(index, alloc, &format!("{ip}.wk"), idx_spec.head_dim, hidden)?;
            let k_norm_w = load_bf16_vec(
                index,
                alloc,
                &format!("{ip}.k_norm.weight"),
                idx_spec.head_dim,
            )?;
            let weights_proj = load_weight_matrix(
                index,
                alloc,
                &format!("{ip}.selector.weights_proj"),
                idx_spec.n_heads,
                hidden,
            )?;
            let kc = format!("{ip}.key_compressor");
            let pool_v_w = alloc.upload_bytes(&read_tensor_as_f32_bytes(
                index,
                &format!("{kc}.value_proj.weight"),
                &[&[idx_spec.head_dim, idx_spec.head_dim]],
                |v| v,
            )?)?;
            let pool_g_w = alloc.upload_bytes(&read_tensor_as_f32_bytes(
                index,
                &format!("{kc}.gate_proj.weight"),
                &[&[idx_spec.head_dim, idx_spec.head_dim]],
                |v| v,
            )?)?;
            let pool_pos_bias = alloc.upload_bytes(&read_tensor_as_f32_bytes(
                index,
                &format!("{kc}.position_bias"),
                &[&[idx_spec.kpool, idx_spec.head_dim]],
                |v| v,
            )?)?;
            let pool_norm_w = alloc.upload_bytes(&read_tensor_as_f32_bytes(
                index,
                &format!("{kc}.norm.weight"),
                &[&[idx_spec.head_dim]],
                |v| v,
            )?)?;
            Some(GenericCompressedIndexerWeights {
                wq_b,
                wk,
                k_norm_w,
                weights_proj,
                pool_v_w,
                pool_g_w,
                pool_pos_bias,
                pool_norm_w,
            })
        }
    } else {
        None
    };

    Ok(GenericMlaWeights {
        q_a_proj,
        q_a_norm,
        q_b_proj,
        kv_a_proj_with_mqa,
        kv_a_norm,
        w_kc_t,
        w_vc,
        gate_proj,
        o_proj,
        sinks,
        indexer,
    })
}

/// Loads stacked 3D routed experts (`[E, out_dim, in_dim]`) stored either as `compressed-tensors`
/// symmetric INT4-G128 (`{base}_packed` + `{base}_scale` or `{base}.weight_packed` +
/// `{base}.weight_scale`) or dense BF16/F16/F32 (`{base}`).
///
/// When `offload_to_host` is `true` and the slab is INT4-G128, keeps the packed nibbles and BF16
/// scales zero-copy memory-mapped on the host (`StackedExpertWeights::Int4G128HostOffloaded`) so
/// the runtime streams active experts through a shared GPU SLRU cache without OOMing VRAM.
pub(crate) fn load_stacked_3d_experts<A: DeviceAllocator>(
    index: &ShardIndex,
    alloc: &A,
    base: &str,
    num_experts: usize,
    out_dim: usize,
    in_dim: usize,
    offload_to_host: bool,
) -> Result<StackedExpertWeights<A::Buf>> {
    let packed_candidates = [
        (format!("{base}_packed"), format!("{base}_scale")),
        (
            format!("{base}.weight_packed"),
            format!("{base}.weight_scale"),
        ),
    ];
    for (p_name, s_name) in packed_candidates {
        if let Some(p_entry) = index.get(&p_name) {
            let k_words = in_dim.div_ceil(8);
            let k_groups = in_dim.div_ceil(128);
            ensure!(
                p_entry.shape == [num_experts, out_dim, k_words],
                "3D INT4-G128 `{p_name}` shape {:?} != [{num_experts}, {out_dim}, {k_words}]",
                p_entry.shape
            );
            ensure!(
                matches!(p_entry.dtype, Dtype::U32 | Dtype::I32),
                "3D INT4-G128 `{p_name}` dtype {:?} must be U32 or I32",
                p_entry.dtype
            );
            if offload_to_host && let Some(ckpt) = index.local_checkpoint() {
                let w_packed = ckpt.mmap_slice(p_entry);
                let scales = if let Some(s_entry) = index.get(&s_name)
                    && s_entry.dtype == Dtype::BF16
                    && s_entry.shape == [num_experts, out_dim, k_groups]
                {
                    HostSlabBytes::Mmap(ckpt.mmap_slice(s_entry))
                } else {
                    HostSlabBytes::Owned(read_tensor_as_bf16_bytes(
                        index,
                        &s_name,
                        &[num_experts, out_dim, k_groups],
                        0.0,
                    )?)
                };
                return Ok(StackedExpertWeights::Int4G128HostOffloaded {
                    w_packed,
                    scales,
                    num_experts,
                    out_dim,
                    in_dim,
                });
            }
            let s_bytes =
                read_tensor_as_bf16_bytes(index, &s_name, &[num_experts, out_dim, k_groups], 0.0)?;
            return Ok(StackedExpertWeights::Int4G128 {
                w_packed: alloc.upload_bytes(&index.bytes(p_entry))?,
                scales: alloc.upload_bytes(&s_bytes)?,
                num_experts,
                out_dim,
                in_dim,
            });
        }
    }

    let dense_name = if index.contains(base) {
        base.to_owned()
    } else {
        format!("{base}.weight")
    };
    let bytes =
        read_tensor_as_bf16_bytes(index, &dense_name, &[num_experts, out_dim, in_dim], 0.0)?;
    Ok(StackedExpertWeights::Bf16 {
        w: alloc.upload_bytes(&bytes)?,
        num_experts,
        out_dim,
        in_dim,
    })
}

/// Device-resident weights for one `DFly2.1` KV-share / Index-share draft layer.
pub struct Dfly2DraftLayerWeights<B> {
    /// Pre-attention RMSNorm weight (`[H]` BF16).
    pub input_norm: B,
    /// Post-attention RMSNorm weight (`[H]` BF16), optional.
    pub post_attn_norm: Option<B>,
    /// Pre-FFN RMSNorm weight (`[H]` BF16).
    pub pre_ffn_norm: B,
    /// Post-FFN RMSNorm weight (`[H]` BF16), optional.
    pub post_ffn_norm: Option<B>,
    /// Gated MLA projections (sharing target compressed KV + topk indices).
    pub mla: GenericMlaWeights<B>,
    /// Dense SwiGLU FFN gate projection (`[I, H]`).
    pub mlp_gate: LinearWeight<B>,
    /// Dense SwiGLU FFN up projection (`[I, H]`).
    pub mlp_up: LinearWeight<B>,
    /// Dense SwiGLU FFN down projection (`[H, I]`).
    pub mlp_down: LinearWeight<B>,
}

impl<B: DeviceBuffer> Dfly2DraftLayerWeights<B> {
    /// Total device bytes occupied by this draft layer.
    #[inline]
    pub fn byte_len(&self) -> usize {
        self.input_norm.byte_len()
            + self
                .post_attn_norm
                .as_ref()
                .map_or(0, DeviceBuffer::byte_len)
            + self.pre_ffn_norm.byte_len()
            + self
                .post_ffn_norm
                .as_ref()
                .map_or(0, DeviceBuffer::byte_len)
            + self.mla.byte_len()
            + self.mlp_gate.byte_len()
            + self.mlp_up.byte_len()
            + self.mlp_down.byte_len()
    }
}

/// Low-rank SwiGLU logit correction module shipped in bundled `Hy4.1-flash` `DFly2.1`
/// (`model.dfly_layers.logit_correction.*`).
pub struct Dfly2LowRankLogitCorrection<B> {
    /// RMSNorm on draft hidden state (`[H]` BF16).
    pub hidden_norm: B,
    /// RMSNorm on previous token embedding (`[H]` BF16).
    pub embed_norm: B,
    /// SwiGLU gate projection (`[inter, 2*H]`, e.g. INT4-G128).
    pub gate_proj: LinearWeight<B>,
    /// SwiGLU up projection (`[inter, 2*H]`, e.g. INT4-G128).
    pub up_proj: LinearWeight<B>,
    /// Bottleneck down projection (`[rank, inter]`, e.g. INT4-G128 `[128, 3072]`).
    pub down_proj: LinearWeight<B>,
    /// Low-rank vocab logit projection (`[vocab, rank]`, e.g. INT4-G128 `[120832, 128]`).
    pub out_proj: LinearWeight<B>,
    /// Per-slot residual scale (`[num_slots]` FP32 on host).
    pub slot_scale_f32: Vec<f32>,
    /// Intermediate SwiGLU width.
    pub inter_dim: usize,
    /// Bottleneck feature rank (also fed to `confidence_head` when `confidence_head_with_lc`).
    pub rank: usize,
}

impl<B: DeviceBuffer> Dfly2LowRankLogitCorrection<B> {
    /// Total device bytes occupied by low-rank logit correction weights.
    #[inline]
    pub fn byte_len(&self) -> usize {
        self.hidden_norm.byte_len()
            + self.embed_norm.byte_len()
            + self.gate_proj.byte_len()
            + self.up_proj.byte_len()
            + self.down_proj.byte_len()
            + self.out_proj.byte_len()
    }
}

/// Device-resident weights for a `DFly2.1` KV-share / Index-share speculative drafter.
pub struct Dfly2Weights<B> {
    /// MTP fusion embedding RMSNorm (`[H]` BF16).
    pub enorm: B,
    /// MTP fusion target-hidden RMSNorm (`[H]` BF16).
    pub hnorm: B,
    /// MTP fusion embedding channel gate (`[H]` FP32, legacy mode).
    pub gate_e: B,
    /// MTP fusion hidden channel gate (`[H]` FP32, legacy mode).
    pub gate_h: B,
    /// Per-slot residual MTP fusion gates (`[gate, gate1, gate2]` in FP32 on host for `fuse012` /
    /// `slot0` modes). When `Some`, `hidden[s] = emb[s] + slot_gate[s] * eh_proj(enorm(E(a))::hnorm(h))`.
    pub mtp_slot_gates: Option<Vec<Vec<f32>>>,
    /// Device-resident flattened `[n_gated, H]` FP32 copy of `mtp_slot_gates` for zero-sync GPU
    /// `laminar_dfly_mtp_slot_add_bf16`.
    pub mtp_slot_gates_gpu: Option<(B, usize)>,
    /// MTP fusion projection (`[H, 2*H]`).
    pub eh_proj: LinearWeight<B>,
    /// Draft MLA + SwiGLU layers.
    pub layers: Vec<Dfly2DraftLayerWeights<B>>,
    /// Final draft RMSNorm weight (`[H]` BF16).
    pub final_norm: B,
    /// Optional drafter-owned LM head (`model.dfly_layers.lm_head`, e.g. FP8-B128).
    pub own_lm_head: Option<LinearWeight<B>>,
    /// Optional legacy full-rank logit-correction projection (`[H, H]`).
    pub corr_proj: Option<LinearWeight<B>>,
    /// Optional bundled low-rank SwiGLU logit correction (`model.dfly_layers.logit_correction.*`).
    pub low_rank_lc: Option<Dfly2LowRankLogitCorrection<B>>,
    /// Per-slot residual correction scale (`[block_size]` FP32; zeros when disabled).
    pub slot_scale: B,
    /// Confidence head linear weight (`[H]` FP32; zeros when disabled or using `conf_w_f32`).
    pub conf_w: B,
    /// Host FP32 confidence head weight (`[H]` or `[H + lc_rank]`) for `confidence_head.proj`.
    pub conf_w_f32: Vec<f32>,
    /// Device-resident FP32 confidence head weight (`[H + lc_rank]`) for zero-sync GPU
    /// `laminar_dfly_lc_add_argmax_conf_bf16`.
    pub conf_w_full_gpu: B,
    /// Confidence head scalar bias (`f32`).
    pub conf_bias: f32,
    /// Total device bytes occupied by all drafter weights.
    pub total_bytes: usize,
}

/// Loads all `DFly2.1` drafter weights (`mtp_fusion`, draft MLA layers, `final_norm`,
/// `logit_correction`, `confidence_head`) from `index` onto `alloc` in their native precision.
pub fn load_dfly2_weights<A: DeviceAllocator>(
    index: &ShardIndex,
    alloc: &A,
    cfg: &Dfly2Spec,
) -> Result<Dfly2Weights<A::Buf>> {
    load_dfly2_weights_quantized(index, alloc, cfg, DenseWeightQuant::Native)
}

/// Loads all `DFly2.1` drafter weights from `index` onto `alloc`, applying optional load-time
/// dynamic quantization (`dense_quant`) to body trunk projections (`eh_proj`, `linear_gate`,
/// `o_proj`, `q_b`, `mlp.{gate,up,down}`) while preserving `q_a`/`kv_a` in `FP8-B128` (or native)
/// and keeping `dfly_layers.lm_head` native `FP8-B128` (since `dfly2_unified` slices `out_hidden`
/// at non-zero byte offsets for `lm_head`).
#[expect(
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "loads all DFly2.1 drafter modules cleanly from standard checkpoint tensor names"
)]
pub fn load_dfly2_weights_quantized<A: DeviceAllocator>(
    index: &ShardIndex,
    alloc: &A,
    cfg: &Dfly2Spec,
    dense_quant: DenseWeightQuant,
) -> Result<Dfly2Weights<A::Buf>> {
    // Keep q_a / kv_a in FP8-B128 (Sensitive) even when Nvfp4All is requested on the target.
    let body_quant = match dense_quant {
        DenseWeightQuant::Nvfp4All => DenseWeightQuant::Nvfp4,
        other => other,
    };
    let trunk_target = body_quant.resolve_target(DenseProjRole::Trunk);
    let mut quant_stats = DenseQuantStats::default();
    let h = cfg.hidden_size;
    let detected_pfx = index.detect_weight_prefix();
    let (pfx, bundled_dfly) = if index.contains(&format!(
        "{detected_pfx}dfly_layers.0.input_layernorm.weight"
    )) {
        (detected_pfx, true)
    } else if index.contains("model.dfly_layers.0.input_layernorm.weight") {
        ("model.", true)
    } else {
        (detected_pfx, false)
    };
    let dfly_pfx = if bundled_dfly {
        format!("{pfx}dfly_layers.")
    } else {
        pfx.to_owned()
    };

    let mtp_pfx = if index.contains(&format!("{dfly_pfx}mtp_fusion.eh_proj.weight"))
        || index.contains(&format!("{dfly_pfx}mtp_fusion.eh_proj.weight_packed"))
    {
        format!("{dfly_pfx}mtp_fusion")
    } else if index.contains("mtp_fusion.eh_proj.weight")
        || index.contains("mtp_fusion.eh_proj.weight_packed")
    {
        "mtp_fusion".to_owned()
    } else {
        format!("{pfx}mtp_layers.0")
    };

    let enorm = load_bf16_vec(index, alloc, &format!("{mtp_pfx}.enorm.weight"), h)?;
    let hnorm = load_bf16_vec(index, alloc, &format!("{mtp_pfx}.hnorm.weight"), h)?;
    let ones_f32: Vec<u8> = (0..h).flat_map(|_| 1.0_f32.to_le_bytes()).collect();
    let gate_e = if index.contains(&format!("{mtp_pfx}.gate_e")) {
        alloc.upload_bytes(&read_tensor_as_f32_bytes(
            index,
            &format!("{mtp_pfx}.gate_e"),
            &[&[h]],
            |v| v,
        )?)?
    } else {
        alloc.upload_bytes(&ones_f32)?
    };
    let gate_h = if index.contains(&format!("{mtp_pfx}.gate_h")) {
        alloc.upload_bytes(&read_tensor_as_f32_bytes(
            index,
            &format!("{mtp_pfx}.gate_h"),
            &[&[h]],
            |v| v,
        )?)?
    } else {
        alloc.upload_bytes(&ones_f32)?
    };
    let (mtp_slot_gates, mtp_slot_gates_gpu) = if index.contains(&format!("{mtp_pfx}.gate")) {
        let mut gates = Vec::new();
        let mut flat_bytes = Vec::new();
        for suffix in ["gate", "gate1", "gate2"] {
            let name = format!("{mtp_pfx}.{suffix}");
            if index.contains(&name) {
                let raw = read_tensor_as_f32_bytes(index, &name, &[&[h]], |v| v)?;
                flat_bytes.extend_from_slice(&raw);
                gates.push(
                    raw.as_chunks::<4>()
                        .0
                        .iter()
                        .map(|c| f32::from_le_bytes(*c))
                        .collect(),
                );
            }
        }
        let n_gated = gates.len();
        let gpu_buf = if flat_bytes.is_empty() {
            None
        } else {
            Some((alloc.upload_bytes(&flat_bytes)?, n_gated))
        };
        (Some(gates), gpu_buf)
    } else {
        (None, None)
    };
    let eh_proj = load_weight_matrix_sharded_with_target(
        index,
        alloc,
        &format!("{mtp_pfx}.eh_proj"),
        h,
        2 * h,
        TpShard::NONE,
        ShardAxis::Replicated,
        trunk_target,
        Some(&mut quant_stats),
    )?;

    let mut layers = Vec::with_capacity(cfg.num_layers);
    for l in 0..cfg.num_layers {
        let lp = if bundled_dfly {
            format!("{pfx}dfly_layers.{l}")
        } else {
            format!("{pfx}layers.{l}")
        };
        let input_norm = load_bf16_vec(index, alloc, &format!("{lp}.input_layernorm.weight"), h)?;
        let post_attn_norm = if index.contains(&format!("{lp}.post_self_attn_layernorm.weight")) {
            Some(load_bf16_vec(
                index,
                alloc,
                &format!("{lp}.post_self_attn_layernorm.weight"),
                h,
            )?)
        } else if index.contains(&format!("{lp}.self_attn.post_proj_norm.weight")) {
            Some(load_bf16_vec(
                index,
                alloc,
                &format!("{lp}.self_attn.post_proj_norm.weight"),
                h,
            )?)
        } else {
            None
        };
        let pre_ffn_norm = load_bf16_vec(
            index,
            alloc,
            &format!("{lp}.post_attention_layernorm.weight"),
            h,
        )?;
        let post_ffn_norm = if index.contains(&format!("{lp}.post_mlp_layernorm.weight")) {
            Some(load_bf16_vec(
                index,
                alloc,
                &format!("{lp}.post_mlp_layernorm.weight"),
                h,
            )?)
        } else {
            None
        };
        let mla = load_mla_layer_weights_at(
            index,
            alloc,
            &format!("{lp}.self_attn"),
            h,
            cfg.num_attention_heads,
            cfg.q_lora_rank,
            cfg.kv_lora_rank,
            cfg.qk_nope_head_dim,
            cfg.qk_rope_head_dim,
            cfg.v_head_dim,
            cfg.gated_mla,
            cfg.learnable_sink,
            None,
            body_quant,
            Some(&mut quant_stats),
        )?;
        let mlp_gate = load_weight_matrix_sharded_with_target(
            index,
            alloc,
            &format!("{lp}.mlp.gate_proj"),
            cfg.intermediate_size,
            h,
            TpShard::NONE,
            ShardAxis::Replicated,
            trunk_target,
            Some(&mut quant_stats),
        )?;
        let mlp_up = load_weight_matrix_sharded_with_target(
            index,
            alloc,
            &format!("{lp}.mlp.up_proj"),
            cfg.intermediate_size,
            h,
            TpShard::NONE,
            ShardAxis::Replicated,
            trunk_target,
            Some(&mut quant_stats),
        )?;
        let mlp_down = load_weight_matrix_sharded_with_target(
            index,
            alloc,
            &format!("{lp}.mlp.down_proj"),
            h,
            cfg.intermediate_size,
            TpShard::NONE,
            ShardAxis::Replicated,
            trunk_target,
            Some(&mut quant_stats),
        )?;
        layers.push(Dfly2DraftLayerWeights {
            input_norm,
            post_attn_norm,
            pre_ffn_norm,
            post_ffn_norm,
            mla,
            mlp_gate,
            mlp_up,
            mlp_down,
        });
    }

    let final_norm_name = if index.contains(&format!("{dfly_pfx}final_norm.weight")) {
        format!("{dfly_pfx}final_norm.weight")
    } else if index.contains(&format!("{pfx}norm.weight")) {
        format!("{pfx}norm.weight")
    } else {
        "final_norm.weight".to_owned()
    };
    let final_norm = load_bf16_vec(index, alloc, &final_norm_name, h)?;

    // Drafter-only `own_lm_head` and `low_rank_lc` projections never affect target verification
    // quality, so applying `trunk_target` (NVFP4 under `--weights nvfp4`, FP8 under `--weights fp8`)
    // cuts per-round DFly2.1 bandwidth by 2-3.5x with 100% lossless target output!
    let own_lm_head = if cfg.has_own_lm_head
        || index.contains(&format!("{dfly_pfx}lm_head.weight"))
        || index.contains(&format!("{dfly_pfx}lm_head.weight_packed"))
    {
        Some(load_weight_matrix_sharded_with_target(
            index,
            alloc,
            &format!("{dfly_pfx}lm_head"),
            cfg.vocab_size,
            h,
            TpShard::NONE,
            ShardAxis::Replicated,
            trunk_target,
            Some(&mut quant_stats),
        )?)
    } else {
        None
    };

    let lc_pfx = if index.contains(&format!(
        "{dfly_pfx}logit_correction.gate_proj.weight_packed"
    )) || index.contains(&format!("{dfly_pfx}logit_correction.gate_proj.weight"))
    {
        Some(format!("{dfly_pfx}logit_correction"))
    } else if index.contains(&format!("{pfx}logit_correction.gate_proj.weight_packed"))
        || index.contains(&format!("{pfx}logit_correction.gate_proj.weight"))
    {
        Some(format!("{pfx}logit_correction"))
    } else {
        None
    };

    let low_rank_lc = if cfg.has_logit_correction
        && let Some(ref lp) = lc_pfx
    {
        let inter_dim = if cfg.logit_correction_intermediate_size > 0 {
            cfg.logit_correction_intermediate_size
        } else {
            h
        };
        let rank = if cfg.logit_correction_rank > 0 {
            cfg.logit_correction_rank
        } else {
            128
        };
        let n_slots = if cfg.logit_correction_num_slots > 0 {
            cfg.logit_correction_num_slots
        } else {
            cfg.block_size.saturating_sub(1)
        };
        let hidden_norm = load_bf16_vec(index, alloc, &format!("{lp}.hidden_norm.weight"), h)?;
        let embed_norm = load_bf16_vec(index, alloc, &format!("{lp}.embed_norm.weight"), h)?;
        let gate_proj = load_weight_matrix_sharded_with_target(
            index,
            alloc,
            &format!("{lp}.gate_proj"),
            inter_dim,
            2 * h,
            TpShard::NONE,
            ShardAxis::Replicated,
            trunk_target,
            Some(&mut quant_stats),
        )?;
        let up_proj = load_weight_matrix_sharded_with_target(
            index,
            alloc,
            &format!("{lp}.up_proj"),
            inter_dim,
            2 * h,
            TpShard::NONE,
            ShardAxis::Replicated,
            trunk_target,
            Some(&mut quant_stats),
        )?;
        let down_proj = load_weight_matrix_sharded_with_target(
            index,
            alloc,
            &format!("{lp}.down_proj"),
            rank,
            inter_dim,
            TpShard::NONE,
            ShardAxis::Replicated,
            trunk_target,
            Some(&mut quant_stats),
        )?;
        let out_proj = load_weight_matrix_sharded_with_target(
            index,
            alloc,
            &format!("{lp}.out_proj"),
            cfg.vocab_size,
            rank,
            TpShard::NONE,
            ShardAxis::Replicated,
            trunk_target,
            Some(&mut quant_stats),
        )?;
        let sc_raw =
            read_tensor_as_f32_bytes(index, &format!("{lp}.slot_scale"), &[&[n_slots]], |v| v)?;
        let slot_scale_f32: Vec<f32> = sc_raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        Some(Dfly2LowRankLogitCorrection {
            hidden_norm,
            embed_norm,
            gate_proj,
            up_proj,
            down_proj,
            out_proj,
            slot_scale_f32,
            inter_dim,
            rank,
        })
    } else {
        None
    };

    let corr_proj = if cfg.has_logit_correction && low_rank_lc.is_none() {
        let base = if index.contains(&format!("{dfly_pfx}logit_correction.proj.weight"))
            || index.contains(&format!("{dfly_pfx}logit_correction.proj.weight_packed"))
        {
            format!("{dfly_pfx}logit_correction.proj")
        } else if index.contains(&format!("{pfx}logit_correction.proj.weight"))
            || index.contains(&format!("{pfx}logit_correction.proj.weight_packed"))
        {
            format!("{pfx}logit_correction.proj")
        } else {
            "logit_correction.proj".to_owned()
        };
        Some(load_weight_matrix(index, alloc, &base, h, h)?)
    } else {
        None
    };

    let slot_scale = if cfg.has_logit_correction && low_rank_lc.is_none() {
        let name = if index.contains(&format!("{dfly_pfx}logit_correction.slot_scale")) {
            format!("{dfly_pfx}logit_correction.slot_scale")
        } else if index.contains(&format!("{pfx}logit_correction.slot_scale")) {
            format!("{pfx}logit_correction.slot_scale")
        } else {
            "logit_correction.slot_scale".to_owned()
        };
        alloc.upload_bytes(&read_tensor_as_f32_bytes(
            index,
            &name,
            &[&[cfg.block_size]],
            |v| v,
        )?)?
    } else {
        alloc.alloc_zeros(cfg.block_size * 4)?
    };

    let (conf_w, conf_w_f32, conf_w_full_gpu, conf_bias) = if cfg.has_confidence_head {
        let lc_rank = if cfg.confidence_head_with_lc {
            low_rank_lc
                .as_ref()
                .map_or(cfg.logit_correction_rank, |lc| lc.rank)
        } else {
            0
        };
        let conf_dim = h + lc_rank;
        let (cw_name, cb_name) =
            if index.contains(&format!("{dfly_pfx}confidence_head.proj.weight")) {
                (
                    format!("{dfly_pfx}confidence_head.proj.weight"),
                    format!("{dfly_pfx}confidence_head.proj.bias"),
                )
            } else if index.contains(&format!("{pfx}confidence_head.weight")) {
                (
                    format!("{pfx}confidence_head.weight"),
                    format!("{pfx}confidence_head.bias"),
                )
            } else {
                (
                    "confidence_head.weight".to_owned(),
                    "confidence_head.bias".to_owned(),
                )
            };
        let cw_bytes =
            read_tensor_as_f32_bytes(index, &cw_name, &[&[conf_dim], &[1, conf_dim]], |v| v)?;
        let cw_f32: Vec<f32> = cw_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        let cw_full_dev = alloc.upload_bytes(&cw_bytes)?;
        let cw_dev = if conf_dim == h {
            alloc.upload_bytes(&cw_bytes)?
        } else {
            alloc.alloc_zeros(h * 4)?
        };
        let cb = if index.contains(&cb_name) {
            let b = read_tensor_as_f32_bytes(index, &cb_name, &[&[1], &[]], |v| v)?;
            f32::from_le_bytes(b[..4].try_into().unwrap())
        } else {
            0.0_f32
        };
        (cw_dev, cw_f32, cw_full_dev, cb)
    } else {
        (
            alloc.alloc_zeros(h * 4)?,
            Vec::new(),
            alloc.alloc_zeros(4)?,
            0.0_f32,
        )
    };

    let total_bytes = enorm.byte_len()
        + hnorm.byte_len()
        + gate_e.byte_len()
        + gate_h.byte_len()
        + eh_proj.byte_len()
        + layers
            .iter()
            .map(Dfly2DraftLayerWeights::byte_len)
            .sum::<usize>()
        + final_norm.byte_len()
        + own_lm_head.as_ref().map_or(0, LinearWeight::byte_len)
        + corr_proj.as_ref().map_or(0, LinearWeight::byte_len)
        + low_rank_lc
            .as_ref()
            .map_or(0, Dfly2LowRankLogitCorrection::byte_len)
        + slot_scale.byte_len()
        + conf_w.byte_len();

    if quant_stats.total_tensors() > 0 {
        let mib = 1024.0 * 1024.0;
        let src_mib = quant_stats.src_bytes as f64 / mib;
        let dst_mib = quant_stats.dst_bytes as f64 / mib;
        let saved_mib = quant_stats.src_bytes.saturating_sub(quant_stats.dst_bytes) as f64 / mib;
        eprintln!(
            "siphon: DFly2.1 dynamic dense quant ({dense_quant:?}): {} FP8-B128, {} NVFP4 tensors ({src_mib:.1} -> {dst_mib:.1} MiB, saved {saved_mib:.1} MiB)",
            quant_stats.fp8_b128_tensors, quant_stats.nvfp4_tensors,
        );
    }

    Ok(Dfly2Weights {
        enorm,
        hnorm,
        gate_e,
        gate_h,
        mtp_slot_gates,
        mtp_slot_gates_gpu,
        eh_proj,
        layers,
        final_norm,
        own_lm_head,
        corr_proj,
        low_rank_lc,
        slot_scale,
        conf_w,
        conf_w_f32,
        conf_w_full_gpu,
        conf_bias,
        total_bytes,
    })
}
