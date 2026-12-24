//! Generic, model-agnostic cluster placement & auto-split bridge connecting Siphon's
//! [`DecoderArchSpec`] and host/peer hardware probes to Laminar's
//! [`laminar_core::graph::placement::plan_cluster_placement`].

use std::{fmt::Write as _, process::Command};

use anyhow::{Context as _, Result, bail, ensure};
use laminar_core::graph::placement::{
    ClusterNode, ClusterPlacementPlan, DEFAULT_PCIE_BW_GB_S, DEFAULT_PCIE_RTT_MS,
    DEFAULT_SAFETY_HEADROOM_FRAC, DeviceTier, HostHardwareSpec, PlacementLayerSpec,
    PlacementModelSpec, PlacementObjective, PlacementRequest, QuantTierOption,
    plan_cluster_placement,
};
use siphon::{
    DecoderArchSpec, FfnSpec, KvCacheEncSpec, MixerSpec, MoeActivation, SpeculatorSpec,
    models::qwen4::available_host_ram_bytes,
};

const KIB: u64 = 1024;
const MIB: u64 = 1024 * KIB;
const GIB: u64 = 1024 * MIB;
const TIB: u64 = 1024 * GIB;
const DEFAULT_OS_RESERVE_BYTES: u64 = 8 * GIB;
const DEFAULT_SPARSE_LRU_BYTES: u64 = 2 * GIB;

/// Parses a human-readable byte size string such as `"0"`, `"64G"`, `"64GiB"`, `"512M"`,
/// `"1.5T"`, `"1024K"`, or `"4096B"`.
pub fn parse_byte_size(raw: &str) -> Result<u64> {
    let trimmed = raw.trim();
    ensure!(!trimmed.is_empty(), "byte size cannot be empty");
    if trimmed == "0" {
        return Ok(0);
    }
    let lower = trimmed.to_ascii_lowercase();
    let (num_str, mult): (&str, f64) = if let Some(s) = lower.strip_suffix("tib") {
        (s, TIB as f64)
    } else if let Some(s) = lower.strip_suffix("tb") {
        (s, 1_000_000_000_000.0)
    } else if let Some(s) = lower.strip_suffix('t') {
        (s, TIB as f64)
    } else if let Some(s) = lower.strip_suffix("gib") {
        (s, GIB as f64)
    } else if let Some(s) = lower.strip_suffix("gb") {
        (s, 1_000_000_000.0)
    } else if let Some(s) = lower.strip_suffix('g') {
        (s, GIB as f64)
    } else if let Some(s) = lower.strip_suffix("mib") {
        (s, MIB as f64)
    } else if let Some(s) = lower.strip_suffix("mb") {
        (s, 1_000_000.0)
    } else if let Some(s) = lower.strip_suffix('m') {
        (s, MIB as f64)
    } else if let Some(s) = lower.strip_suffix("kib") {
        (s, KIB as f64)
    } else if let Some(s) = lower.strip_suffix("kb") {
        (s, 1_000.0)
    } else if let Some(s) = lower.strip_suffix('k') {
        (s, KIB as f64)
    } else if let Some(s) = lower.strip_suffix('b') {
        (s, 1.0)
    } else {
        (lower.as_str(), 1.0)
    };
    let val: f64 = num_str
        .trim()
        .parse()
        .with_context(|| format!("invalid byte size `{raw}`"))?;
    ensure!(
        val.is_finite() && val >= 0.0,
        "byte size must be finite and non-negative (got `{raw}`)"
    );
    #[expect(
        clippy::cast_sign_loss,
        reason = "val >= 0.0 and mult >= 1.0 are validated above"
    )]
    Ok((val * mult).round() as u64)
}

/// Parses `--cpu-ram <SIZE>`: `"0"` (default, CPU tier OFF), `"auto"` (50% of available host RAM
/// above OS reserve), or any human byte size (`"64G"`, `"64GiB"`, `"512M"`, ...).
pub fn parse_cpu_ram_arg(raw: &str) -> Result<u64> {
    let trimmed = raw.trim();
    if trimmed.eq_ignore_ascii_case("auto") {
        let avail = probe_total_and_avail_host_ram().1;
        let free = avail.saturating_sub(DEFAULT_OS_RESERVE_BYTES);
        return Ok(free / 2);
    }
    parse_byte_size(trimmed)
}

/// Parses `--layer-split <auto|COUNTS>` into explicit per-stage layer counts (`Vec::new()` for
/// `"auto"` or omitted, triggering [`auto_layer_split`] via Laminar's cluster planner).
pub fn parse_layer_split_arg(raw: Option<&str>) -> Result<Vec<usize>> {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(Vec::new());
    };
    if s.eq_ignore_ascii_case("auto") {
        return Ok(Vec::new());
    }
    let mut counts = Vec::new();
    for part in s.split(',') {
        let trimmed = part.trim();
        let n: usize = trimmed
            .parse()
            .with_context(|| format!("invalid --layer-split count `{trimmed}` (expected `auto` or comma-separated integers like `20,32`)"))?;
        ensure!(n > 0, "--layer-split counts must be positive (got 0)");
        counts.push(n);
    }
    Ok(counts)
}

/// Parses `--objective <latency|throughput|balanced>` into [`PlacementObjective`].
pub fn parse_placement_objective(raw: &str) -> Result<PlacementObjective> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "latency" | "min-latency" | "min_latency" => Ok(PlacementObjective::MinLatency),
        "throughput" | "max-throughput" | "max_throughput" => Ok(PlacementObjective::MaxThroughput),
        "balanced" => Ok(PlacementObjective::Balanced),
        other => bail!(
            "unknown placement objective `{other}`; expected latency, throughput, or balanced"
        ),
    }
}

/// Derives a generic [`PlacementModelSpec`] directly from a [`DecoderArchSpec`] with zero
/// hardcoded model names.
#[must_use]
#[expect(
    clippy::too_many_lines,
    reason = "maps all generic DecoderArchSpec mixer, FFN/MoE, sparse-table, and speculator fields onto PlacementModelSpec"
)]
pub fn build_placement_model_spec(
    spec: &DecoderArchSpec,
    target_context_tokens: usize,
    has_dfly2: bool,
) -> PlacementModelSpec {
    let num_layers = spec.layers.len();
    let hidden = spec.hidden as u64;
    let vocab = spec.vocab as u64;
    let streams = spec.residual_streams.max(1) as u64;

    // BF16 embeddings & LM head (0 for LM head when tied).
    let embed_bytes = vocab.saturating_mul(hidden).saturating_mul(2);
    let lm_head_bytes = if spec.lm_head.tied_embeddings {
        0
    } else {
        vocab.saturating_mul(hidden).saturating_mul(2)
    };
    let activation_bytes_per_tok = streams
        .saturating_mul(hidden)
        .saturating_mul(2)
        .saturating_add(if streams > 1 { streams * 4 } else { 0 });

    let kv_bpe = |enc: KvCacheEncSpec| -> u64 {
        match enc {
            KvCacheEncSpec::Bf16 => 2,
            KvCacheEncSpec::Fp8E4m3 | KvCacheEncSpec::Nvfp4 => 1,
        }
    };

    // Detect if dense weights are typically FP8/quantized vs BF16 from layer KV/MoE signals.
    let any_moe = spec
        .layers
        .iter()
        .any(|l| matches!(l.ffn, Some(FfnSpec::Moe { .. })));
    let dense_bpe: u64 = if any_moe || streams > 1 { 1 } else { 2 };

    let mut layers = Vec::with_capacity(num_layers);
    let mut has_sparse_tables = false;

    for (idx, layer) in spec.layers.iter().enumerate() {
        let mut dense_w = 0u64;
        let mut kv_per_tok = 0u64;

        match &layer.mixer {
            MixerSpec::None => {}
            MixerSpec::GqaAttn {
                n_q,
                n_kv,
                head_dim,
                window,
                output_gate,
                kv_enc,
                ..
            } => {
                let q_proj = hidden.saturating_mul((*n_q * *head_dim) as u64);
                let kv_proj = hidden.saturating_mul((2 * *n_kv * *head_dim) as u64);
                let o_proj = ((*n_q * *head_dim) as u64).saturating_mul(hidden);
                let gate_proj = if *output_gate { q_proj } else { 0 };
                let attn_params = q_proj
                    .saturating_add(kv_proj)
                    .saturating_add(o_proj)
                    .saturating_add(gate_proj);
                dense_w = dense_w.saturating_add(attn_params.saturating_mul(dense_bpe));
                if let Some(win) = window {
                    let ring_bytes = (*win as u64)
                        .saturating_mul(2 * (*n_kv * *head_dim) as u64)
                        .saturating_mul(kv_bpe(*kv_enc));
                    dense_w = dense_w.saturating_add(ring_bytes);
                } else {
                    kv_per_tok = (2 * (*n_kv * *head_dim) as u64).saturating_mul(kv_bpe(*kv_enc));
                }
            }
            MixerSpec::SparseAttn {
                n_q,
                n_kv,
                head_dim,
                kv_enc,
                indexer_heads,
                indexer_head_dim,
                has_indexer,
                ..
            } => {
                // Low-rank / latent Q/O projections + shared-KV compressor + optional indexer.
                let q_proj = hidden.saturating_mul((*n_q * *head_dim) as u64);
                let kv_proj = hidden.saturating_mul((*n_kv * *head_dim) as u64);
                let o_proj = ((*n_q * *head_dim) as u64).saturating_mul(hidden);
                let idx_proj = if *has_indexer {
                    hidden.saturating_mul((*indexer_heads * *indexer_head_dim) as u64)
                } else {
                    0
                };
                // Factor 1/2 accounts for low-rank Q/O LoRA factorization in latent sparse attn.
                let attn_params = (q_proj / 2)
                    .saturating_add(kv_proj)
                    .saturating_add(o_proj / 2)
                    .saturating_add(idx_proj / 2);
                dense_w = dense_w.saturating_add(attn_params.saturating_mul(dense_bpe));
                // Only KV-owner layers (`kv_source_layer.is_none()`) allocate compressed KV + indexer K.
                if layer.kv_source_layer.is_none() {
                    let latent_kv = ((*n_kv * *head_dim) as u64).saturating_mul(kv_bpe(*kv_enc));
                    let idx_k = if *has_indexer {
                        (*indexer_head_dim as u64).saturating_mul(2)
                    } else {
                        0
                    };
                    kv_per_tok = latent_kv.saturating_add(idx_k);
                }
            }
            MixerSpec::Mla {
                n_q,
                q_lora_rank,
                kv_lora_rank,
                qk_nope_head_dim,
                qk_rope_head_dim,
                v_head_dim,
                kv_enc,
                ..
            } => {
                let q_head_dim = (*qk_nope_head_dim + *qk_rope_head_dim) as u64;
                let q_params = if let Some(qr) = q_lora_rank {
                    let qr = *qr as u64;
                    hidden
                        .saturating_mul(qr)
                        .saturating_add(qr.saturating_mul((*n_q as u64).saturating_mul(q_head_dim)))
                } else {
                    hidden.saturating_mul((*n_q as u64).saturating_mul(q_head_dim))
                };
                let kv_latent = (*kv_lora_rank + *qk_rope_head_dim) as u64;
                let kv_a = hidden.saturating_mul(kv_latent);
                let kv_b = (*kv_lora_rank as u64).saturating_mul(
                    (*n_q as u64).saturating_mul((*qk_nope_head_dim + *v_head_dim) as u64),
                );
                let o_proj = ((*n_q * *v_head_dim) as u64).saturating_mul(hidden);
                dense_w = dense_w.saturating_add(
                    q_params
                        .saturating_add(kv_a)
                        .saturating_add(kv_b)
                        .saturating_add(o_proj)
                        .saturating_mul(dense_bpe),
                );
                kv_per_tok = kv_latent.saturating_mul(kv_bpe(*kv_enc));
            }
            MixerSpec::Gdn {
                n_qk_heads,
                n_v_heads,
                qk_head_dim,
                v_head_dim,
                ..
            }
            | MixerSpec::Gdp {
                n_qk_heads,
                n_v_heads,
                qk_head_dim,
                v_head_dim,
                ..
            } => {
                let d_v = (*n_v_heads * *v_head_dim) as u64;
                let d_k = (*n_qk_heads * *qk_head_dim) as u64;
                let gdn_params = hidden.saturating_mul(d_v * 3 + d_k * 2);
                dense_w = dense_w.saturating_add(gdn_params.saturating_mul(dense_bpe));
            }
            MixerSpec::Mamba2 {
                num_heads,
                head_dim,
                ssm_state_size,
                n_groups,
                ..
            } => {
                let d_inner = (*num_heads * *head_dim) as u64;
                let d_bc = (2 * *n_groups * *ssm_state_size) as u64;
                let in_proj = hidden.saturating_mul(2 * d_inner + d_bc + *num_heads as u64);
                let out_proj = d_inner.saturating_mul(hidden);
                dense_w =
                    dense_w.saturating_add(in_proj.saturating_add(out_proj).saturating_mul(2));
            }
        }

        // Norms + multi-stream mHC mixing weights.
        dense_w = dense_w.saturating_add(hidden.saturating_mul(4));
        if streams > 1 {
            let mix_rows = (2 + streams) * streams;
            dense_w = dense_w.saturating_add(
                2 * mix_rows
                    .saturating_mul(streams.saturating_mul(hidden))
                    .saturating_mul(4),
            );
        }

        let mut moe_w = 0u64;
        let mut moe_act = 0u64;
        if let Some(ffn) = &layer.ffn {
            match ffn {
                FfnSpec::DenseSwiGlu { intermediate_size } => {
                    let params = 3u64
                        .saturating_mul(hidden)
                        .saturating_mul(*intermediate_size as u64);
                    dense_w = dense_w.saturating_add(params.saturating_mul(dense_bpe));
                }
                FfnSpec::DenseRelu2 {
                    intermediate_size, ..
                } => {
                    let params = 2u64
                        .saturating_mul(hidden)
                        .saturating_mul(*intermediate_size as u64);
                    dense_w = dense_w.saturating_add(params.saturating_mul(dense_bpe));
                }
                FfnSpec::Moe {
                    num_experts,
                    top_k,
                    expert_intermediate_size,
                    shared_experts,
                    shared_intermediate_size,
                    latent_dim,
                    activation,
                    ..
                } => {
                    let n_mats: u64 = if matches!(
                        activation,
                        MoeActivation::Relu2 | MoeActivation::ClampedRelu2 { .. }
                    ) {
                        2
                    } else {
                        3
                    };
                    let in_d = latent_dim.map_or(hidden, |ld| ld as u64);
                    // Native routed MoE footprint modeled at 4.5 bpw NVFP4 (`9/16` B/param).
                    let per_expert_params = n_mats
                        .saturating_mul(in_d)
                        .saturating_mul(*expert_intermediate_size as u64);
                    moe_w = per_expert_params
                        .saturating_mul(*num_experts as u64)
                        .saturating_mul(9)
                        / 16;
                    moe_act = per_expert_params
                        .saturating_mul(*top_k as u64)
                        .saturating_mul(9)
                        / 16;
                    if *shared_experts > 0 && *shared_intermediate_size > 0 {
                        let sh_params = n_mats
                            .saturating_mul(hidden)
                            .saturating_mul(*shared_intermediate_size as u64);
                        dense_w = dense_w.saturating_add(sh_params.saturating_mul(dense_bpe));
                    }
                    // Router gate weights (BF16).
                    dense_w = dense_w.saturating_add(
                        hidden.saturating_mul(*num_experts as u64).saturating_mul(2),
                    );
                }
            }
        }

        let sparse_table_bytes = spec
            .embed
            .per_layer_embed_layers
            .iter()
            .position(|&l| l == idx)
            .and_then(|pos| spec.embed.per_layer_table_bytes.get(pos).copied())
            .unwrap_or(0);
        if sparse_table_bytes > 0 {
            has_sparse_tables = true;
        }
        let sparse_table_lru_ram_bytes = if sparse_table_bytes > 0 {
            DEFAULT_SPARSE_LRU_BYTES.min(sparse_table_bytes)
        } else {
            0
        };

        layers.push(PlacementLayerSpec {
            dense_weight_bytes: dense_w,
            dense_active_bytes_per_tok: dense_w,
            moe_weight_bytes: moe_w,
            moe_active_bytes_per_tok: moe_act,
            kv_bytes_per_tok: kv_per_tok,
            kv_source_layer: layer.kv_source_layer,
            candidate_source_layer: layer.candidate_source_layer,
            sparse_table_bytes,
            sparse_table_lru_ram_bytes,
        });
    }

    // Speculative drafter footprint and preferred target tap layers on the final stage.
    let (drafter_bytes, drafter_target_layers) = match &spec.speculator {
        SpeculatorSpec::None => {
            if has_dfly2 {
                let tail: Vec<usize> = (num_layers.saturating_sub(3)..num_layers).collect();
                let est = 3u64
                    .saturating_mul(hidden)
                    .saturating_mul(hidden)
                    .saturating_mul(12);
                (est, tail)
            } else {
                (0, Vec::new())
            }
        }
        SpeculatorSpec::DSpark {
            num_layers: nl,
            target_layer_ids,
            n_routed_experts,
            ..
        } => {
            let per_layer_moe = 3u64
                .saturating_mul(hidden)
                .saturating_mul(hidden / 2)
                .saturating_mul((*n_routed_experts).max(1) as u64)
                .saturating_mul(9)
                / 16;
            let est =
                (*nl as u64).saturating_mul(per_layer_moe.saturating_add(hidden * hidden * 4));
            let targets = if has_dfly2 {
                let mut t = target_layer_ids.clone();
                if t.is_empty() && num_layers >= 3 {
                    t.extend(num_layers - 3..num_layers);
                }
                t
            } else {
                target_layer_ids.clone()
            };
            (est, targets)
        }
        SpeculatorSpec::DFly2 {
            num_layers: nl,
            target_kv_layers,
            target_index_layers,
            ..
        } => {
            let mut targets = target_kv_layers.clone();
            for &l in target_index_layers {
                if !targets.contains(&l) {
                    targets.push(l);
                }
            }
            let est = (*nl as u64)
                .saturating_mul(hidden)
                .saturating_mul(hidden)
                .saturating_mul(10);
            (est, targets)
        }
        SpeculatorSpec::DFlash2 {
            num_layers: nl,
            target_layer_ids,
            ..
        } => {
            let est = (*nl as u64)
                .saturating_mul(hidden)
                .saturating_mul(hidden)
                .saturating_mul(8);
            (est, target_layer_ids.clone())
        }
        SpeculatorSpec::Mtp { num_layers: nl, .. } => {
            let est = (*nl as u64)
                .saturating_mul(hidden)
                .saturating_mul(hidden)
                .saturating_mul(8);
            (est, Vec::new())
        }
    };

    // Ordered candidate precision / disk-offload tiers (highest quality first).
    let mut quant_tiers = vec![QuantTierOption::native()];
    if has_sparse_tables {
        quant_tiers.push(QuantTierOption {
            name: "nvme-offload".to_owned(),
            offload_sparse_tables_to_disk: true,
            moe_weight_scale: 1.0,
            moe_active_scale: 1.0,
            quality_penalty: 0.01,
        });
    }
    if any_moe {
        quant_tiers.push(QuantTierOption {
            name: "spark-2x-3bpw".to_owned(),
            offload_sparse_tables_to_disk: has_sparse_tables,
            moe_weight_scale: 3.0625 / 4.50,
            moe_active_scale: 3.0625 / 4.50,
            quality_penalty: 0.15,
        });
        quant_tiers.push(QuantTierOption {
            name: "spark-2x-2.9bpw".to_owned(),
            offload_sparse_tables_to_disk: has_sparse_tables,
            moe_weight_scale: 2.8958 / 4.50,
            moe_active_scale: 2.8958 / 4.50,
            quality_penalty: 0.25,
        });
        quant_tiers.push(QuantTierOption {
            name: "absvq-2.1bpw".to_owned(),
            offload_sparse_tables_to_disk: has_sparse_tables,
            moe_weight_scale: 2.0625 / 4.50,
            moe_active_scale: 2.0625 / 4.50,
            quality_penalty: 0.50,
        });
    }

    PlacementModelSpec {
        num_layers,
        embed_bytes,
        lm_head_bytes,
        drafter_bytes,
        activation_bytes_per_tok,
        target_context_tokens,
        drafter_target_layers,
        layers,
        quant_tiers,
    }
}

/// Probes local GPU(s) (CUDA via `nvidia-smi` or Apple Silicon unified memory), host RAM, free
/// local disk space, and opt-in `--cpu-ram` offload cap (`cpu_ram_bytes == 0` disables the CPU
/// compute tier).
#[must_use]
pub fn build_local_host_hardware(cpu_ram_bytes: u64) -> Vec<HostHardwareSpec> {
    let host_id = local_hostname();
    let (total_ram, _avail_ram) = probe_total_and_avail_host_ram();
    let disk_bytes = probe_free_disk_bytes();

    #[cfg(target_os = "macos")]
    {
        let usable_unified = total_ram.saturating_sub(DEFAULT_OS_RESERVE_BYTES);
        let bw = estimate_apple_silicon_bw_gb_s();
        vec![HostHardwareSpec {
            host_id,
            gpu_vram_bytes: usable_unified,
            gpu_bandwidth_gb_s: bw,
            gpu_tier: DeviceTier::Unified,
            p2p_domain: None,
            total_host_ram_bytes: total_ram,
            os_reserve_bytes: DEFAULT_OS_RESERVE_BYTES,
            cpu_offload_max_bytes: cpu_ram_bytes,
            cpu_bandwidth_gb_s: bw * 0.5,
            pcie_bw_gb_s: DEFAULT_PCIE_BW_GB_S,
            pcie_rtt_ms: DEFAULT_PCIE_RTT_MS,
            disk_bytes,
            lan_rtt_ms: 0.2,
            lan_bw_gb_s: 1.25,
        }]
    }

    #[cfg(not(target_os = "macos"))]
    {
        if let Some(gpus) = probe_nvidia_gpus(&host_id, total_ram, disk_bytes, cpu_ram_bytes)
            && !gpus.is_empty()
        {
            return gpus;
        }
        vec![HostHardwareSpec {
            host_id,
            gpu_vram_bytes: 0,
            gpu_bandwidth_gb_s: 0.0,
            gpu_tier: DeviceTier::CpuHost,
            p2p_domain: None,
            total_host_ram_bytes: total_ram,
            os_reserve_bytes: DEFAULT_OS_RESERVE_BYTES,
            cpu_offload_max_bytes: if cpu_ram_bytes > 0 {
                cpu_ram_bytes
            } else {
                total_ram.saturating_sub(DEFAULT_OS_RESERVE_BYTES)
            },
            cpu_bandwidth_gb_s: 80.0,
            pcie_bw_gb_s: DEFAULT_PCIE_BW_GB_S,
            pcie_rtt_ms: DEFAULT_PCIE_RTT_MS,
            disk_bytes,
            lan_rtt_ms: 0.2,
            lan_bw_gb_s: 1.25,
        }]
    }
}

/// Builds [`HostHardwareSpec`] nodes for a preset datacenter/workstation GPU profile
/// (`count` identical GPUs in the same NVLink/PCIe P2P domain, e.g. `1xB200-SXM` or `8xH100-SXM`).
#[must_use]
pub fn build_profile_host_hardware(
    profile: &super::device::GpuHardwareProfile,
    count: usize,
    cpu_ram_bytes: u64,
) -> Vec<HostHardwareSpec> {
    let n = count.max(1);
    let total_ram = cpu_ram_bytes.max(256 * GIB);
    (0..n)
        .map(|idx| HostHardwareSpec {
            host_id: if n == 1 {
                profile.id.to_owned()
            } else {
                format!("{}-gpu{idx}", profile.id)
            },
            gpu_vram_bytes: (profile.vram_gib as u64) * GIB,
            gpu_bandwidth_gb_s: profile.bandwidth_gb_s,
            gpu_tier: DeviceTier::Gpu,
            p2p_domain: Some(0),
            total_host_ram_bytes: if idx == 0 { total_ram } else { 0 },
            os_reserve_bytes: if idx == 0 {
                DEFAULT_OS_RESERVE_BYTES
            } else {
                0
            },
            cpu_offload_max_bytes: if idx == 0 { cpu_ram_bytes } else { 0 },
            cpu_bandwidth_gb_s: 120.0,
            pcie_bw_gb_s: DEFAULT_PCIE_BW_GB_S,
            pcie_rtt_ms: DEFAULT_PCIE_RTT_MS,
            disk_bytes: 1024 * GIB,
            lan_rtt_ms: 0.2,
            lan_bw_gb_s: 1.25,
        })
        .collect()
}

/// Parses heterogeneous remote peer hardware specifications passed via `--peer-specs`.
///
/// Supports:
/// - Key-value form: `host=spark-b,vram=115G,bw=273,tier=unified,disk=234G,ram=128G,cpu_ram=0,lan_rtt=0.15,lan_bw=12.5`
///   (including `gpu=h200-sxm` / `profile=b200-sxm` to pre-fill VRAM & bandwidth from a built-in GPU profile)
/// - Built-in datacenter GPU profile shorthand: `a100-80gb`, `h100-sxm`, `h200-sxm`, `b200-sxm`,
///   `rtx-pro-6000` (optionally prefixed with `Nx`, e.g. `4xh200-sxm`)
/// - Positional shorthand: `spark-b:115G:273[:unified[:234G]]`
pub fn parse_peer_hardware_specs(raw_specs: &[String]) -> Result<Vec<HostHardwareSpec>> {
    let mut out = Vec::with_capacity(raw_specs.len());
    for (idx, raw) in raw_specs.iter().enumerate() {
        let trimmed = raw.trim();
        ensure!(!trimmed.is_empty(), "--peer-specs entry {idx} is empty");
        if !trimmed.contains('=')
            && !trimmed.contains(':')
            && let Ok((count, profile)) = super::device::parse_gpu_profile_spec(trimmed)
        {
            out.extend(build_profile_host_hardware(profile, count, 0));
            continue;
        }
        let mut spec = HostHardwareSpec {
            host_id: format!("peer{idx}"),
            gpu_vram_bytes: 32 * GIB,
            gpu_bandwidth_gb_s: 1000.0,
            gpu_tier: DeviceTier::Gpu,
            total_host_ram_bytes: 64 * GIB,
            os_reserve_bytes: DEFAULT_OS_RESERVE_BYTES,
            disk_bytes: 500 * GIB,
            ..HostHardwareSpec::default()
        };

        if trimmed.contains('=') {
            for part in trimmed.split(',') {
                let (k, v) = part.split_once('=').ok_or_else(|| {
                    anyhow::anyhow!("invalid --peer-specs pair `{part}` (expected key=value)")
                })?;
                let key = k.trim().to_ascii_lowercase();
                let val = v.trim();
                match key.as_str() {
                    "host" | "id" | "name" => val.clone_into(&mut spec.host_id),
                    "gpu" | "profile" => {
                        let (_, profile) = super::device::parse_gpu_profile_spec(val)?;
                        spec.gpu_vram_bytes = (profile.vram_gib as u64) * GIB;
                        spec.gpu_bandwidth_gb_s = profile.bandwidth_gb_s;
                        spec.gpu_tier = DeviceTier::Gpu;
                    }
                    "vram" | "mem" | "memory" => spec.gpu_vram_bytes = parse_byte_size(val)?,
                    "bw" | "bandwidth" => {
                        spec.gpu_bandwidth_gb_s = val
                            .parse()
                            .with_context(|| format!("invalid bw `{val}` in --peer-specs"))?;
                    }
                    "tier" => spec.gpu_tier = parse_device_tier(val)?,
                    "disk" | "nvme" => spec.disk_bytes = parse_byte_size(val)?,
                    "ram" | "host_ram" => spec.total_host_ram_bytes = parse_byte_size(val)?,
                    "os_reserve" => spec.os_reserve_bytes = parse_byte_size(val)?,
                    "cpu_ram" => spec.cpu_offload_max_bytes = parse_byte_size(val)?,
                    "cpu_bw" => {
                        spec.cpu_bandwidth_gb_s = val
                            .parse()
                            .with_context(|| format!("invalid cpu_bw `{val}`"))?;
                    }
                    "lan_rtt" => {
                        spec.lan_rtt_ms = val
                            .parse()
                            .with_context(|| format!("invalid lan_rtt `{val}`"))?;
                    }
                    "lan_bw" => {
                        spec.lan_bw_gb_s = val
                            .parse()
                            .with_context(|| format!("invalid lan_bw `{val}`"))?;
                    }
                    "p2p" => {
                        spec.p2p_domain = Some(
                            val.parse()
                                .with_context(|| format!("invalid p2p domain `{val}`"))?,
                        );
                    }
                    other => bail!("unknown --peer-specs key `{other}`"),
                }
            }
        } else {
            let parts: Vec<&str> = trimmed.split(':').collect();
            ensure!(
                parts.len() >= 3,
                "invalid --peer-specs shorthand `{trimmed}`; expected `host:vram:bw[:tier[:disk]]`"
            );
            parts[0].trim().clone_into(&mut spec.host_id);
            spec.gpu_vram_bytes = parse_byte_size(parts[1])?;
            spec.gpu_bandwidth_gb_s = parts[2]
                .trim()
                .parse()
                .with_context(|| format!("invalid bw `{}` in `{trimmed}`", parts[2]))?;
            if let Some(t) = parts.get(3) {
                spec.gpu_tier = parse_device_tier(t)?;
            }
            if let Some(d) = parts.get(4) {
                spec.disk_bytes = parse_byte_size(d)?;
            }
        }
        out.push(spec);
    }
    Ok(out)
}

fn parse_device_tier(raw: &str) -> Result<DeviceTier> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "gpu" | "discrete" | "cuda" => Ok(DeviceTier::Gpu),
        "unified" | "metal" | "spark" | "gb10" => Ok(DeviceTier::Unified),
        "cpu" | "cpu_host" | "host" => Ok(DeviceTier::CpuHost),
        other => bail!("unknown device tier `{other}`; expected gpu, unified, or cpu"),
    }
}

/// Runs Laminar's [`plan_cluster_placement`] for `spec` across `hosts` and returns the optimal
/// [`ClusterPlacementPlan`].
pub fn plan_for_arch_spec(
    spec: &DecoderArchSpec,
    hosts: &[HostHardwareSpec],
    target_context_tokens: usize,
    has_dfly2: bool,
    objective: PlacementObjective,
) -> Result<ClusterPlacementPlan> {
    let nodes: Vec<ClusterNode> = hosts
        .iter()
        .flat_map(HostHardwareSpec::expand_nodes)
        .collect();
    let model = build_placement_model_spec(spec, target_context_tokens, has_dfly2);
    plan_cluster_placement(&PlacementRequest {
        nodes,
        model,
        objective,
        safety_headroom_frac: DEFAULT_SAFETY_HEADROOM_FRAC,
        prefer_dp_for_concurrency: false,
    })
}

/// Computes automatic per-stage layer counts via Laminar's [`plan_cluster_placement`] for
/// `--layer-split auto` (or omitted `--layer-split` on multi-device / multi-host runs).
pub fn auto_layer_split(
    spec: &DecoderArchSpec,
    num_stages: usize,
    target_context_tokens: usize,
    cpu_ram_bytes: u64,
    peer_specs: &[HostHardwareSpec],
) -> Result<Vec<usize>> {
    ensure!(num_stages > 0, "num_stages must be positive");
    let mut hosts = build_local_host_hardware(cpu_ram_bytes);
    if !peer_specs.is_empty() {
        hosts.extend_from_slice(peer_specs);
    }
    // If local probe returned fewer hosts than requested local `--devices` stages, replicate the
    // primary host template for each requested ordinal so DP partitions across `num_stages`.
    while hosts.len() < num_stages {
        let mut clone = hosts[0].clone();
        clone.host_id = format!("{}-dev{}", hosts[0].host_id, hosts.len());
        clone.cpu_offload_max_bytes = 0;
        hosts.push(clone);
    }
    if hosts.len() > num_stages {
        hosts.truncate(num_stages);
    }
    let plan = plan_for_arch_spec(
        spec,
        &hosts,
        target_context_tokens,
        false,
        PlacementObjective::MinLatency,
    )?;
    if plan.stages.len() == num_stages {
        let counts: Vec<usize> = plan
            .stages
            .iter()
            .map(|s| s.layer_end - s.layer_start)
            .collect();
        if counts.iter().sum::<usize>() == spec.layers.len() && counts.iter().all(|&c| c > 0) {
            return Ok(counts);
        }
    }
    // Fallback when solver collapses to SingleNode (e.g. model fits on 1 GPU) while user
    // explicitly requested `num_stages` PP devices: split cleanly respecting KV-owner groups.
    let total = spec.layers.len();
    let base = total / num_stages;
    let rem = total % num_stages;
    Ok((0..num_stages)
        .map(|i| base + usize::from(i < rem))
        .collect())
}

/// Formats a [`ClusterPlacementPlan`] into a clean multi-line CLI report.
#[must_use]
pub fn format_cluster_placement_plan(plan: &ClusterPlacementPlan) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "cluster placement: strategy={:?} | quant_tier={} | sparse_disk_offload={} | zero_kv_crossings={} | est_decode={:.2} ms/tok ({:.1} tok/s)",
        plan.strategy,
        plan.selected_quant_tier,
        if plan.offload_sparse_tables_to_disk {
            "yes"
        } else {
            "no"
        },
        if plan.zero_kv_crossings { "yes" } else { "no" },
        plan.est_decode_ms,
        plan.est_tok_per_sec,
    );
    let _ = writeln!(
        out,
        "  {:<5} {:<20} {:<8} {:<10} {:>10} {:>10} {:>10} {:>10}",
        "stage", "node", "tier", "layers", "vram_GiB", "disk_GiB", "host_GiB", "ms/tok"
    );
    for (idx, st) in plan.stages.iter().enumerate() {
        let _ = writeln!(
            out,
            "  {:<5} {:<20} {:<8} {:<10} {:>10.2} {:>10.2} {:>10.2} {:>10.2}",
            idx,
            st.node_id,
            format!("{:?}", st.tier),
            format!("{}..{}", st.layer_start, st.layer_end),
            st.est_vram_bytes as f64 / (GIB as f64),
            st.est_disk_bytes as f64 / (GIB as f64),
            st.est_attached_host_ram_bytes as f64 / (GIB as f64),
            st.est_decode_ms,
        );
    }
    for note in &plan.notes {
        let _ = writeln!(out, "  note: {note}");
    }
    out
}

fn local_hostname() -> String {
    std::env::var("HOSTNAME")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| {
            Command::new("hostname")
                .output()
                .ok()
                .filter(|o| o.status.success())
                .and_then(|o| String::from_utf8(o.stdout).ok())
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty())
        })
        .unwrap_or_else(|| "local".to_owned())
}

fn probe_total_and_avail_host_ram() -> (u64, u64) {
    let avail = available_host_ram_bytes().map_or(32 * GIB, |v| v as u64);
    #[cfg(target_os = "macos")]
    {
        let total = Command::new("sysctl")
            .args(["-n", "hw.memsize"])
            .output()
            .ok()
            .filter(|o| o.status.success())
            .and_then(|o| String::from_utf8(o.stdout).ok())
            .and_then(|s| s.trim().parse::<u64>().ok())
            .unwrap_or_else(|| avail.max(64 * GIB));
        (total, avail.min(total))
    }
    #[cfg(not(target_os = "macos"))]
    {
        let total = std::fs::read_to_string("/proc/meminfo")
            .ok()
            .and_then(|text| {
                text.lines()
                    .find_map(|l| l.strip_prefix("MemTotal:"))
                    .and_then(|r| r.split_whitespace().next())
                    .and_then(|n| n.parse::<u64>().ok())
                    .map(|kib| kib.saturating_mul(1024))
            })
            .unwrap_or_else(|| avail.max(64 * GIB));
        (total, avail.min(total))
    }
}

fn probe_free_disk_bytes() -> u64 {
    let out = Command::new("df").args(["-k", "."]).output().ok();
    if let Some(o) = out
        && o.status.success()
        && let Ok(text) = String::from_utf8(o.stdout)
        && let Some(line) = text.lines().nth(1)
    {
        let cols: Vec<&str> = line.split_whitespace().collect();
        if let Some(avail_kib) = cols.get(3).and_then(|s| s.parse::<u64>().ok()) {
            return avail_kib.saturating_mul(1024);
        }
    }
    512 * GIB
}

#[cfg(target_os = "macos")]
fn estimate_apple_silicon_bw_gb_s() -> f64 {
    let brand = Command::new("sysctl")
        .args(["-n", "machdep.cpu.brand_string"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .unwrap_or_default();
    let lower = brand.to_ascii_lowercase();
    if lower.contains("ultra") {
        800.0
    } else if lower.contains("max") {
        546.0
    } else if lower.contains("pro") {
        273.0
    } else {
        153.0
    }
}

#[cfg(not(target_os = "macos"))]
fn probe_nvidia_gpus(
    host_id: &str,
    total_ram: u64,
    disk_bytes: u64,
    cpu_ram_bytes: u64,
) -> Option<Vec<HostHardwareSpec>> {
    let out = Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,memory.total,memory.free",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8(out.stdout).ok()?;
    let mut specs = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        let mut fields = line.split(',');
        let name = fields.next()?.trim();
        let total_mib = fields.next().and_then(|s| s.trim().parse::<u64>().ok());
        let free_mib = fields.next().and_then(|s| s.trim().parse::<u64>().ok());
        let (tier, vram) = match (total_mib, free_mib) {
            (Some(_), Some(free)) => (DeviceTier::Gpu, free.saturating_mul(MIB)),
            _ => (
                DeviceTier::Unified,
                total_ram.saturating_sub(DEFAULT_OS_RESERVE_BYTES),
            ),
        };
        let bw = estimate_nvidia_bw_gb_s(name);
        specs.push(HostHardwareSpec {
            host_id: if idx == 0 {
                host_id.to_owned()
            } else {
                format!("{host_id}-gpu{idx}")
            },
            gpu_vram_bytes: vram,
            gpu_bandwidth_gb_s: bw,
            gpu_tier: tier,
            p2p_domain: Some(0),
            total_host_ram_bytes: if idx == 0 { total_ram } else { 0 },
            os_reserve_bytes: if idx == 0 {
                DEFAULT_OS_RESERVE_BYTES
            } else {
                0
            },
            cpu_offload_max_bytes: if idx == 0 { cpu_ram_bytes } else { 0 },
            cpu_bandwidth_gb_s: 80.0,
            pcie_bw_gb_s: DEFAULT_PCIE_BW_GB_S,
            pcie_rtt_ms: DEFAULT_PCIE_RTT_MS,
            disk_bytes,
            lan_rtt_ms: 0.2,
            lan_bw_gb_s: 1.25,
        });
    }
    Some(specs)
}

#[cfg(any(not(target_os = "macos"), test))]
fn estimate_nvidia_bw_gb_s(name: &str) -> f64 {
    if name.contains("B300") || name.contains("B200") || name.contains("GB200") {
        8000.0
    } else if name.contains("H200") {
        4800.0
    } else if name.contains("H100") {
        3350.0
    } else if name.contains("A100") {
        2000.0
    } else if name.contains("PRO 6000") {
        1800.0
    } else if name.contains("5090") {
        1792.0
    } else if name.contains("4090") {
        1008.0
    } else if name.contains("5080") {
        960.0
    } else if name.contains("GB10") || name.contains("Spark") {
        273.0
    } else {
        600.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use laminar_core::graph::placement::PlacementStrategy;

    fn dsv41_full_spec() -> DecoderArchSpec {
        let mut compress_ratios = vec![0usize; 40];
        for r in &mut compress_ratios[2..20] {
            *r = 2;
        }
        for r in &mut compress_ratios[20..40] {
            *r = 1;
        }
        let json = serde_json::json!({
            "model_type": "deepseek_v41",
            "hidden_size": 5120,
            "num_hidden_layers": 40,
            "vocab_size": 129_280,
            "num_attention_heads": 64,
            "head_dim": 512,
            "qk_rope_head_dim": 64,
            "hc_mult": 4,
            "n_routed_experts": 384,
            "num_experts_per_tok": 6,
            "moe_intermediate_size": 2304,
            "n_shared_experts": 1,
            "compress_ratios": compress_ratios,
            "kv_source_layer_ids": [2, 8, 14, 20],
            "index_source_layer_ids": [2, 8, 14, 20, 24, 28, 32, 36],
            "candidate_source_layer_id": 20,
            "engram_layer_ids": [1, 14],
            "engram_num_embeddings": [384_006_168u64, 384_016_682u64],
            "engram_head_dim": 256,
            "dspark_block_size": 5,
            "num_nextn_predict_layers": 3,
            "dspark_target_layer_ids": [37, 38, 39],
            "dspark_n_routed_experts": 128,
            "dspark_num_experts_per_tok": 3,
            "scoring_func": "sqrtsoftplus",
            "swiglu_limit": 10.0
        });
        DecoderArchSpec::from_hf_config_str(&json.to_string()).expect("parse dsv41 spec")
    }

    fn llama3_60l_spec() -> DecoderArchSpec {
        DecoderArchSpec::from_hf_config_str(
            r#"{
                "model_type": "llama",
                "hidden_size": 8192,
                "intermediate_size": 28672,
                "num_hidden_layers": 60,
                "num_attention_heads": 64,
                "num_key_value_heads": 8,
                "vocab_size": 128256,
                "rms_norm_eps": 1e-5,
                "rope_theta": 500000.0
            }"#,
        )
        .expect("parse llama3 60L")
    }

    fn muse_glimmer_spec() -> DecoderArchSpec {
        let cfg = siphon::MuseGlimmerConfig::from_json_str(r#"{"model_type": "muse_glimmer"}"#)
            .expect("muse glimmer config");
        DecoderArchSpec::from_muse_glimmer(&cfg)
    }

    #[test]
    fn parses_byte_sizes_and_cpu_ram() {
        assert_eq!(parse_byte_size("0").unwrap(), 0);
        assert_eq!(parse_byte_size("64G").unwrap(), 64 * GIB);
        assert_eq!(parse_byte_size("64GiB").unwrap(), 64 * GIB);
        assert_eq!(parse_byte_size("512M").unwrap(), 512 * MIB);
        assert_eq!(parse_byte_size("1T").unwrap(), TIB);
        assert_eq!(parse_cpu_ram_arg("0").unwrap(), 0);
        assert_eq!(parse_cpu_ram_arg("64G").unwrap(), 64 * GIB);
        assert!(parse_byte_size("not-a-size").is_err());
    }

    #[test]
    fn plans_dsv41_on_two_uneven_dgx_sparks_with_zero_kv_crossings() {
        let spec = dsv41_full_spec();
        let hosts = parse_peer_hardware_specs(&[
            "host=spark-a,vram=115G,bw=273,tier=unified,disk=2829G,lan_rtt=0.15,lan_bw=12.5"
                .to_owned(),
            "host=spark-b,vram=115G,bw=273,tier=unified,disk=234G,lan_rtt=0.15,lan_bw=12.5"
                .to_owned(),
        ])
        .expect("parse 2x spark specs");

        let plan = plan_for_arch_spec(&spec, &hosts, 32_768, false, PlacementObjective::MinLatency)
            .expect("plan 2x spark dsv41");
        assert_eq!(plan.strategy, PlacementStrategy::PipelineParallel);
        assert_eq!(plan.stages.len(), 2);
        assert!(
            plan.offload_sparse_tables_to_disk,
            "104.5 GB Engram must offload to disk on 2x Spark"
        );
        assert!(
            plan.zero_kv_crossings,
            "2x Spark DS-V4.1 split must have 0 KV crossings! stages={:?}",
            plan.stages
        );
        // Cut at layer 20 keeps Engram layers [1, 14] on spark-a (2829 GB NVMe) and [20..40] on spark-b!
        assert_eq!(plan.stages[0].layer_start, 0);
        assert_eq!(plan.stages[0].layer_end, 20);
        assert_eq!(plan.stages[1].layer_start, 20);
        assert_eq!(plan.stages[1].layer_end, 40);
        let formatted = format_cluster_placement_plan(&plan);
        assert!(formatted.contains("zero_kv_crossings=yes"));
        assert!(formatted.contains("0..20"));
        assert!(formatted.contains("20..40"));
    }

    #[test]
    fn plans_uneven_axiom_plus_talos_and_cpu_ram_toggle() {
        let llama = llama3_60l_spec();
        // Uneven Axiom M5 Max (110 GiB unified) + Talos RTX 5090 (30 GiB discrete, 1792 GB/s)
        let hosts = parse_peer_hardware_specs(&[
            "host=axiom,vram=110G,bw=546,tier=unified,disk=2000G,lan_rtt=0.3,lan_bw=1.25"
                .to_owned(),
            "host=talos,vram=30G,bw=1792,tier=gpu,ram=128G,disk=2000G,lan_rtt=0.3,lan_bw=1.25"
                .to_owned(),
        ])
        .expect("parse axiom + talos");
        let plan = plan_for_arch_spec(&llama, &hosts, 8192, false, PlacementObjective::MinLatency)
            .expect("plan llama3 60L on axiom + talos");
        assert_eq!(plan.strategy, PlacementStrategy::PipelineParallel);
        assert_eq!(plan.stages.len(), 2);
        // Talos (30G) must receive strictly fewer layers than Axiom (110G)!
        let axiom_layers = plan
            .stages
            .iter()
            .find(|s| s.host_id == "axiom")
            .map_or(0, |s| s.layer_end - s.layer_start);
        let talos_layers = plan
            .stages
            .iter()
            .find(|s| s.host_id == "talos")
            .map_or(0, |s| s.layer_end - s.layer_start);
        assert!(
            axiom_layers > talos_layers,
            "uneven split should assign more layers to Axiom 110G ({axiom_layers}) than Talos 30G ({talos_layers})"
        );
        assert_eq!(axiom_layers + talos_layers, 60);

        // Compare `--cpu-ram 0` (CPU tier OFF) vs `--cpu-ram 64G` (CPU tier ON) on a 24 GiB GPU host
        let mg = muse_glimmer_spec();
        let gpu_only = HostHardwareSpec {
            host_id: "box".to_owned(),
            gpu_vram_bytes: 24 * GIB,
            gpu_bandwidth_gb_s: 1008.0,
            gpu_tier: DeviceTier::Gpu,
            total_host_ram_bytes: 128 * GIB,
            os_reserve_bytes: 8 * GIB,
            cpu_offload_max_bytes: 0,
            disk_bytes: 1000 * GIB,
            ..HostHardwareSpec::default()
        };
        let nodes_off = gpu_only.expand_nodes();
        assert_eq!(nodes_off.len(), 1);
        assert_eq!(nodes_off[0].attached_host_ram_bytes, 120 * GIB);

        let mut gpu_plus_cpu = gpu_only;
        gpu_plus_cpu.cpu_offload_max_bytes = parse_cpu_ram_arg("64G").unwrap();
        let nodes_on = gpu_plus_cpu.expand_nodes();
        assert_eq!(nodes_on.len(), 2);
        assert_eq!(nodes_on[0].tier, DeviceTier::Gpu);
        assert_eq!(nodes_on[0].attached_host_ram_bytes, 56 * GIB);
        assert_eq!(nodes_on[1].tier, DeviceTier::CpuHost);
        assert_eq!(nodes_on[1].usable_vram_bytes, 64 * GIB);

        // Muse Glimmer (BF16 ~45 GiB) won't fit 24 GiB alone, but fits when --cpu-ram 64G is enabled!
        let mg_plan = plan_for_arch_spec(
            &mg,
            &[gpu_plus_cpu],
            4096,
            false,
            PlacementObjective::MinLatency,
        )
        .expect("plan muse glimmer with --cpu-ram 64G");
        assert_eq!(mg_plan.strategy, PlacementStrategy::PipelineParallel);
        assert!(mg_plan.stages.iter().any(|s| s.tier == DeviceTier::CpuHost));
    }

    #[test]
    fn datacenter_gpu_profiles_expand_in_peer_specs_and_bw_estimator() {
        assert!((estimate_nvidia_bw_gb_s("NVIDIA A100-SXM4-80GB") - 2000.0).abs() < 1e-6);
        assert!((estimate_nvidia_bw_gb_s("NVIDIA H100 80GB HBM3") - 3350.0).abs() < 1e-6);
        assert!((estimate_nvidia_bw_gb_s("NVIDIA H200") - 4800.0).abs() < 1e-6);
        assert!((estimate_nvidia_bw_gb_s("NVIDIA B200") - 8000.0).abs() < 1e-6);
        assert!((estimate_nvidia_bw_gb_s("NVIDIA RTX PRO 6000 Blackwell") - 1800.0).abs() < 1e-6);

        let peers = parse_peer_hardware_specs(&[
            "2xB200-SXM".to_owned(),
            "host=vast-h200,gpu=h200-sxm".to_owned(),
            "rtx-pro-6000".to_owned(),
        ])
        .expect("parse datacenter peer presets");
        assert_eq!(peers.len(), 4);
        assert_eq!(peers[0].gpu_vram_bytes, 180 * GIB);
        assert!((peers[0].gpu_bandwidth_gb_s - 8000.0).abs() < 1e-6);
        assert_eq!(peers[1].gpu_vram_bytes, 180 * GIB);
        assert_eq!(peers[2].host_id, "vast-h200");
        assert_eq!(peers[2].gpu_vram_bytes, 141 * GIB);
        assert!((peers[2].gpu_bandwidth_gb_s - 4800.0).abs() < 1e-6);
        assert_eq!(peers[3].gpu_vram_bytes, 96 * GIB);
        assert!((peers[3].gpu_bandwidth_gb_s - 1800.0).abs() < 1e-6);
    }
}
