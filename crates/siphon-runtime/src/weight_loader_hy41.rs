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
        LinearWeight, StackedExpertWeights,
    },
    weight_loader::{
        DeviceAllocator, ShardIndex, load_bf16_vec, load_weight_matrix, read_tensor_as_bf16_bytes,
        read_tensor_as_f32_bytes,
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
        w_packed: alloc.upload_bytes(index.bytes(p_entry))?,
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
        q: alloc.upload_bytes(index.bytes(w_entry))?,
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

/// Per-head absorbed MLA projection pair `(W_kc^T, W_vc)`.
pub(crate) type AbsorbedMlaKvB<B> = (Vec<LinearWeight<B>>, Vec<LinearWeight<B>>);

/// Splits `kv_b_proj` (`[n_q * (qk_nope + v_head_dim), kv_lora_rank]`) into per-head absorbed
/// `W_kc[h]^T` (`[kv_lora_rank, qk_nope]` BF16) and `W_vc[h]` (`[v_head_dim, kv_lora_rank]` BF16).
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

    let mut w_kc_t = Vec::with_capacity(n_q);
    let mut w_vc = Vec::with_capacity(n_q);
    for h in 0..n_q {
        let head_row0 = h * rows_per_head;
        // W_kc[h]^T: [kv_lora_rank, qk_nope]
        let mut kc_t_bytes = Vec::with_capacity(kv_lora_rank * qk_nope * 2);
        for m in 0..kv_lora_rank {
            for d in 0..qk_nope {
                let v = mat[(head_row0 + d) * kv_lora_rank + m];
                kc_t_bytes.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
            }
        }
        w_kc_t.push(LinearWeight::Bf16 {
            w: alloc.upload_bytes(&kc_t_bytes)?,
            out_dim: kv_lora_rank,
            in_dim: qk_nope,
        });

        // W_vc[h]: [v_head_dim, kv_lora_rank]
        let mut vc_bytes = Vec::with_capacity(v_head_dim * kv_lora_rank * 2);
        for d in 0..v_head_dim {
            let row_off = (head_row0 + qk_nope + d) * kv_lora_rank;
            for m in 0..kv_lora_rank {
                let v = mat[row_off + m];
                vc_bytes.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
            }
        }
        w_vc.push(LinearWeight::Bf16 {
            w: alloc.upload_bytes(&vc_bytes)?,
            out_dim: v_head_dim,
            in_dim: kv_lora_rank,
        });
    }
    Ok((w_kc_t, w_vc))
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
) -> Result<GenericMlaWeights<A::Buf>> {
    let qk_dim = qk_nope + qk_rope;

    let (q_a_proj, q_a_norm, q_b_proj) = if let Some(qr) = q_lora_rank {
        let qa = load_weight_matrix(index, alloc, &format!("{attn_pfx}.q_a_proj"), qr, hidden)?;
        let qn = load_bf16_vec(
            index,
            alloc,
            &format!("{attn_pfx}.q_a_layernorm.weight"),
            qr,
        )?;
        let qb = load_weight_matrix(
            index,
            alloc,
            &format!("{attn_pfx}.q_b_proj"),
            n_q * qk_dim,
            qr,
        )?;
        (Some(qa), Some(qn), qb)
    } else {
        let q = load_weight_matrix(
            index,
            alloc,
            &format!("{attn_pfx}.q_proj"),
            n_q * qk_dim,
            hidden,
        )?;
        (None, None, q)
    };

    let kv_a_proj_with_mqa = load_weight_matrix(
        index,
        alloc,
        &format!("{attn_pfx}.kv_a_proj_with_mqa"),
        kv_lora_rank + qk_rope,
        hidden,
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
        Some(load_weight_matrix(
            index,
            alloc,
            &gate_base,
            n_q * v_head_dim,
            hidden,
        )?)
    } else {
        None
    };

    let o_proj = load_weight_matrix(
        index,
        alloc,
        &format!("{attn_pfx}.o_proj"),
        hidden,
        n_q * v_head_dim,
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
pub(crate) fn load_stacked_3d_experts<A: DeviceAllocator>(
    index: &ShardIndex,
    alloc: &A,
    base: &str,
    num_experts: usize,
    out_dim: usize,
    in_dim: usize,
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
            let s_bytes =
                read_tensor_as_bf16_bytes(index, &s_name, &[num_experts, out_dim, k_groups], 0.0)?;
            return Ok(StackedExpertWeights::Int4G128 {
                w_packed: alloc.upload_bytes(index.bytes(p_entry))?,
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

/// Device-resident weights for a `DFly2.1` KV-share / Index-share speculative drafter.
pub struct Dfly2Weights<B> {
    /// MTP fusion embedding RMSNorm (`[H]` BF16).
    pub enorm: B,
    /// MTP fusion target-hidden RMSNorm (`[H]` BF16).
    pub hnorm: B,
    /// MTP fusion embedding channel gate (`[H]` FP32).
    pub gate_e: B,
    /// MTP fusion hidden channel gate (`[H]` FP32).
    pub gate_h: B,
    /// MTP fusion projection (`[H, 2*H]`).
    pub eh_proj: LinearWeight<B>,
    /// Draft MLA + SwiGLU layers.
    pub layers: Vec<Dfly2DraftLayerWeights<B>>,
    /// Final draft RMSNorm weight (`[H]` BF16).
    pub final_norm: B,
    /// Optional logit-correction projection (`[H, H]`).
    pub corr_proj: Option<LinearWeight<B>>,
    /// Per-slot residual correction scale (`[block_size]` FP32; zeros when disabled).
    pub slot_scale: B,
    /// Confidence head linear weight (`[H]` FP32; zeros when disabled).
    pub conf_w: B,
    /// Confidence head scalar bias (`f32`).
    pub conf_bias: f32,
    /// Total device bytes occupied by all drafter weights.
    pub total_bytes: usize,
}

/// Loads all `DFly2.1` drafter weights (`mtp_fusion`, draft MLA layers, `final_norm`,
/// `logit_correction`, `confidence_head`) from `index` onto `alloc`.
#[expect(
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "loads all DFly2.1 drafter modules cleanly from standard checkpoint tensor names"
)]
pub fn load_dfly2_weights<A: DeviceAllocator>(
    index: &ShardIndex,
    alloc: &A,
    cfg: &Dfly2Spec,
) -> Result<Dfly2Weights<A::Buf>> {
    let h = cfg.hidden_size;
    let pfx = index.detect_weight_prefix();

    let bundled_dfly = index.contains(&format!("{pfx}dfly_layers.0.input_layernorm.weight"));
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
    let eh_proj = load_weight_matrix(index, alloc, &format!("{mtp_pfx}.eh_proj"), h, 2 * h)?;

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
        )?;
        let mlp_gate = load_weight_matrix(
            index,
            alloc,
            &format!("{lp}.mlp.gate_proj"),
            cfg.intermediate_size,
            h,
        )?;
        let mlp_up = load_weight_matrix(
            index,
            alloc,
            &format!("{lp}.mlp.up_proj"),
            cfg.intermediate_size,
            h,
        )?;
        let mlp_down = load_weight_matrix(
            index,
            alloc,
            &format!("{lp}.mlp.down_proj"),
            h,
            cfg.intermediate_size,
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

    let corr_proj = if cfg.has_logit_correction {
        let base = if index.contains(&format!("{pfx}logit_correction.proj.weight"))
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

    let slot_scale = if cfg.has_logit_correction {
        let name = if index.contains(&format!("{pfx}logit_correction.slot_scale")) {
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

    let (conf_w, conf_bias) = if cfg.has_confidence_head {
        let cw_name = if index.contains(&format!("{pfx}confidence_head.weight")) {
            format!("{pfx}confidence_head.weight")
        } else {
            "confidence_head.weight".to_owned()
        };
        let cb_name = if index.contains(&format!("{pfx}confidence_head.bias")) {
            format!("{pfx}confidence_head.bias")
        } else {
            "confidence_head.bias".to_owned()
        };
        let cw = alloc.upload_bytes(&read_tensor_as_f32_bytes(
            index,
            &cw_name,
            &[&[h], &[1, h]],
            |v| v,
        )?)?;
        let cb = if index.contains(&cb_name) {
            let b = read_tensor_as_f32_bytes(index, &cb_name, &[&[1], &[]], |v| v)?;
            f32::from_le_bytes(b[..4].try_into().unwrap())
        } else {
            0.0_f32
        };
        (cw, cb)
    } else {
        (alloc.alloc_zeros(h * 4)?, 0.0_f32)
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
        + corr_proj.as_ref().map_or(0, LinearWeight::byte_len)
        + slot_scale.byte_len()
        + conf_w.byte_len();

    Ok(Dfly2Weights {
        enorm,
        hnorm,
        gate_e,
        gate_h,
        eh_proj,
        layers,
        final_norm,
        corr_proj,
        slot_scale,
        conf_w,
        conf_bias,
        total_bytes,
    })
}
