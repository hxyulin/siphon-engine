//! Qwen 4 MoE (`qwen4_moe`) configuration and host-side VRAM/context planning.

pub use crate::qwen4::{Qwen4Config, Qwen4LayerType, Qwen4RopeParameters, TokenIdOrList};

/// Default byte width of each Gated DeltaNet recurrent-state element (FP16).
pub const DEFAULT_GDN_STATE_ELEM_BYTES: usize = 2;

/// Maximum concurrent request slots supported by the Qwen 4 CUDA backend.
pub const MAX_QWEN4_STREAMS: usize = 128;

/// Minimum host RAM reserved for the OS and non-KV buffers when sizing `fp8-host` KV caches.
pub const MIN_HOST_RAM_RESERVE: usize = 4 << 30;

/// Inputs to [`Qwen4CapacityPlan::estimate`].
#[derive(Debug, Clone, Copy)]
pub struct Qwen4PlanInputs {
    /// Free GPU VRAM available before allocating slot states and KV caches (in bytes).
    pub available_vram: usize,
    /// Safety margin to leave free on the device (in bytes).
    pub margin: usize,
    /// Scratch buffer reserve (typically 256 MiB plain, 640 MiB with MTP/DFlash 2).
    pub scratch_reserve: usize,
    /// Requested concurrent stream count (clamped to `1..=MAX_QWEN4_STREAMS`).
    pub requested_streams: usize,
    /// Optional explicit per-slot context capacity requested by the user.
    pub requested_capacity: Option<usize>,
    /// Whether bundled MTP is attached (adds one extra KV layer).
    pub has_mtp: bool,
    /// VRAM bytes per position per QSA layer (depends on BF16 / FP8 / FP8-host KV mode).
    pub kv_vram_bytes_per_pos_per_layer: usize,
    /// Default auto-capacity cap when `requested_capacity` is `None`.
    pub default_cap_limit: usize,
    /// Byte width of GDN recurrent state elements (`2` for FP16/BF16, `4` for FP32).
    pub gdn_state_elem_bytes: usize,
}

/// Computed stream count and per-slot context capacity for a Qwen 4 deployment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Qwen4CapacityPlan {
    /// Admitted concurrent stream count (`<= requested_streams`).
    pub streams: usize,
    /// Per-slot context length capacity in tokens.
    pub capacity: usize,
    /// Fixed per-slot state VRAM (GDN conv + recurrent state + PLE conv) in bytes.
    pub fixed_per_slot: usize,
    /// Variable per-slot QSA KV + indexer VRAM per token position in bytes.
    pub qsa_bytes_per_pos: usize,
    /// Pinned host RAM bytes per stream for offloaded QSA KV caches (`0` for GPU-resident KV).
    pub host_kv_bytes_per_stream: usize,
    /// Total pinned host RAM bytes across all streams and optional MTP (`0` for GPU-resident KV).
    pub total_host_kv_bytes: usize,
}

#[cfg(any(target_os = "linux", test))]
fn parse_meminfo_available_bytes(meminfo: &str) -> Option<usize> {
    for line in meminfo.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let kib: usize = rest.split_whitespace().next()?.parse().ok()?;
            return kib.checked_mul(1024);
        }
    }
    None
}

/// Reads currently available host RAM (`MemAvailable`) from `/proc/meminfo` on Linux.
///
/// Returns `None` on non-Linux hosts or if `/proc/meminfo` cannot be read.
#[must_use]
pub fn available_host_ram_bytes() -> Option<usize> {
    #[cfg(target_os = "linux")]
    {
        let text = std::fs::read_to_string("/proc/meminfo").ok()?;
        parse_meminfo_available_bytes(&text)
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

impl Qwen4CapacityPlan {
    /// Fixed per-slot VRAM bytes for GDN conv state, GDN recurrent state, and PLE conv state.
    #[must_use]
    pub fn fixed_per_slot_bytes(config: &Qwen4Config, gdn_state_elem_bytes: usize) -> usize {
        let gdn_layers = config.num_linear_attention_layers();
        let state_elems = config.linear_num_value_heads
            * config.linear_key_head_dim
            * config.linear_value_head_dim;
        gdn_layers
            * ((config.linear_conv_kernel_dim.saturating_sub(1)) * config.linear_conv_dim() * 2
                + state_elems * gdn_state_elem_bytes)
            + 9 * config.hc_hidden_size() * 2
    }

    /// Approximate VRAM bytes per token position per QSA layer for BF16 (`elem_bytes = 2`) or
    /// FP8 (`elem_bytes = 1`) KV caches, including block scales and compressed indexer keys.
    #[must_use]
    pub fn approx_kv_bytes_per_pos_per_layer(config: &Qwen4Config, kv_elem_bytes: usize) -> usize {
        2 * config.num_key_value_heads * config.head_dim * kv_elem_bytes + 256
    }

    /// Safe pinned-host-RAM budget derived from `available_host_ram`, reserving at least 25%
    /// (and at least [`MIN_HOST_RAM_RESERVE`]) for the OS and non-KV buffers.
    #[must_use]
    pub const fn default_host_kv_budget(available_host_ram: usize) -> usize {
        let quarter = available_host_ram / 4;
        let reserve = if quarter > MIN_HOST_RAM_RESERVE {
            quarter
        } else {
            MIN_HOST_RAM_RESERVE
        };
        available_host_ram.saturating_sub(reserve)
    }

    /// Sizes concurrent streams and per-slot context capacity to fit within `inputs.available_vram`.
    #[must_use]
    pub fn estimate(config: &Qwen4Config, inputs: &Qwen4PlanInputs) -> Self {
        Self::estimate_with_host_budget(config, inputs, 0, None)
    }

    /// Sizes concurrent streams and per-slot context capacity to fit within both
    /// `inputs.available_vram` and an optional pinned host RAM budget (`host_ram_budget`)
    /// when QSA KV caches are offloaded to host memory (`kv_host_bytes_per_pos_per_layer > 0`).
    #[must_use]
    pub fn estimate_with_host_budget(
        config: &Qwen4Config,
        inputs: &Qwen4PlanInputs,
        kv_host_bytes_per_pos_per_layer: usize,
        host_ram_budget: Option<usize>,
    ) -> Self {
        let avail = inputs
            .available_vram
            .saturating_sub(inputs.margin.saturating_add(inputs.scratch_reserve));
        let fixed_per_slot = Self::fixed_per_slot_bytes(config, inputs.gdn_state_elem_bytes);
        let qsa_layers = config.num_full_attention_layers();
        let qsa_bytes_per_pos = qsa_layers.saturating_mul(inputs.kv_vram_bytes_per_pos_per_layer);
        let shared_bytes_per_pos = usize::from(inputs.has_mtp)
            .saturating_mul(inputs.kv_vram_bytes_per_pos_per_layer)
            .saturating_add(64);
        let host_qsa_bytes_per_pos = qsa_layers.saturating_mul(kv_host_bytes_per_pos_per_layer);
        let host_shared_bytes_per_pos =
            usize::from(inputs.has_mtp).saturating_mul(kv_host_bytes_per_pos_per_layer);

        let requested_streams = inputs.requested_streams.clamp(1, MAX_QWEN4_STREAMS);
        let min_cap = inputs
            .requested_capacity
            .map_or(2048, |c| c.clamp(2048, 8192));
        let mut streams = requested_streams;
        while streams > 1 {
            let need_vram = fixed_per_slot.saturating_mul(streams).saturating_add(
                qsa_bytes_per_pos
                    .saturating_mul(streams)
                    .saturating_add(shared_bytes_per_pos)
                    .saturating_mul(min_cap),
            );
            let fits_host = host_ram_budget.is_none_or(|budget| {
                host_qsa_bytes_per_pos
                    .saturating_mul(streams)
                    .saturating_add(host_shared_bytes_per_pos)
                    .saturating_mul(min_cap)
                    <= budget
            });
            if need_vram <= avail && fits_host {
                break;
            }
            streams -= 1;
        }
        let avail_for_kv = avail.saturating_sub(fixed_per_slot.saturating_mul(streams));
        let bytes_per_pos = qsa_bytes_per_pos
            .saturating_mul(streams)
            .saturating_add(shared_bytes_per_pos);
        let mut max_affordable = avail_for_kv / bytes_per_pos.max(1);
        let host_bytes_per_pos = host_qsa_bytes_per_pos
            .saturating_mul(streams)
            .saturating_add(host_shared_bytes_per_pos);
        if let Some(budget) = host_ram_budget
            && host_bytes_per_pos > 0
        {
            max_affordable = max_affordable.min(budget / host_bytes_per_pos);
        }
        let target_cap = inputs.requested_capacity.map_or_else(
            || max_affordable.min(inputs.default_cap_limit),
            |c| c.min(max_affordable),
        );
        let capacity = target_cap.clamp(2048, config.max_position_embeddings);
        let host_kv_bytes_per_stream = host_qsa_bytes_per_pos.saturating_mul(capacity);
        let total_host_kv_bytes = host_bytes_per_pos.saturating_mul(capacity);
        Self {
            streams,
            capacity,
            fixed_per_slot,
            qsa_bytes_per_pos,
            host_kv_bytes_per_stream,
            total_host_kv_bytes,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_qwen4_config() -> Qwen4Config {
        let json = r#"{
            "bos_token_id": 248044,
            "eos_token_id": 248044,
            "hc_count": 4,
            "hc_lowrank": 256,
            "head_dim": 256,
            "heads_per_ngram": 8,
            "hidden_size": 2048,
            "indexer_budget": 2048,
            "indexer_compress_ratio": 4,
            "indexer_head_dim": 128,
            "indexer_kv_heads": 1,
            "indexer_n_heads": 4,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 128,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_value_head_dim": 128,
            "make_ngram_vocab_size_divisible_by": 512,
            "max_position_embeddings": 1048576,
            "moe_intermediate_size": 512,
            "mtp_num_hidden_layers": 1,
            "ngram_size": 3,
            "ngram_vocab_size_base": 10000000,
            "num_attention_heads": 16,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "num_hidden_layers": 40,
            "num_key_value_heads": 2,
            "output_gate_type": "sigmoid",
            "partial_rotary_factor": 0.25,
            "ple_conv_kernel_size": 4,
            "ple_embed_dim": 2048,
            "ple_layer_ids": [2],
            "rms_norm_eps": 1e-06,
            "rope_parameters": {
                "mrope_interleaved": true,
                "mrope_section": [11, 11, 10],
                "partial_rotary_factor": 0.25,
                "rope_theta": 10000000
            },
            "shared_expert_intermediate_size": 512,
            "split_ngram_parts": 128,
            "vocab_size": 248320
        }"#;
        let mut cfg: Qwen4Config = serde_json::from_str(json).expect("parse Qwen4Config");
        cfg.layer_types = (0..40)
            .map(|i| {
                if i % 4 == 3 {
                    Qwen4LayerType::FullAttention
                } else {
                    Qwen4LayerType::LinearAttention
                }
            })
            .collect();
        cfg
    }

    #[test]
    fn admits_up_to_128_streams_when_vram_allows() {
        let cfg = test_qwen4_config();
        let plan = Qwen4CapacityPlan::estimate(
            &cfg,
            &Qwen4PlanInputs {
                available_vram: 64usize << 30,
                margin: 256usize << 20,
                scratch_reserve: 640usize << 20,
                requested_streams: 256,
                requested_capacity: Some(8192),
                has_mtp: true,
                kv_vram_bytes_per_pos_per_layer: 64,
                default_cap_limit: 524_288,
                gdn_state_elem_bytes: DEFAULT_GDN_STATE_ELEM_BYTES,
            },
        );
        assert_eq!(plan.streams, 128);
        assert_eq!(plan.capacity, 8192);
        assert_eq!(plan.host_kv_bytes_per_stream, 0);
        assert_eq!(plan.total_host_kv_bytes, 0);
    }

    #[test]
    fn host_ram_budget_guards_fp8_host_capacity_and_streams() {
        let cfg = test_qwen4_config();
        let fp8_host_bytes_per_layer =
            2 * cfg.num_key_value_heads * (cfg.head_dim + (cfg.head_dim / 32) * 2);
        let inputs = Qwen4PlanInputs {
            available_vram: 64usize << 30,
            margin: 256usize << 20,
            scratch_reserve: 640usize << 20,
            requested_streams: 128,
            requested_capacity: None,
            has_mtp: true,
            kv_vram_bytes_per_pos_per_layer: 64,
            default_cap_limit: 524_288,
            gdn_state_elem_bytes: DEFAULT_GDN_STATE_ELEM_BYTES,
        };

        // 16 GiB host KV budget: VRAM would allow 128 streams x 524K, but host RAM caps capacity.
        let budget = 16usize << 30;
        let plan = Qwen4CapacityPlan::estimate_with_host_budget(
            &cfg,
            &inputs,
            fp8_host_bytes_per_layer,
            Some(budget),
        );
        assert_eq!(plan.streams, 128);
        assert!(plan.capacity < 524_288);
        assert!(plan.total_host_kv_bytes <= budget);
        assert_eq!(
            plan.host_kv_bytes_per_stream,
            10 * fp8_host_bytes_per_layer * plan.capacity
        );
        assert_eq!(
            plan.total_host_kv_bytes,
            (10 * plan.streams + 1) * fp8_host_bytes_per_layer * plan.capacity
        );

        // Very tight 1 GiB host KV budget: scales down stream count to preserve min_cap = 2048.
        let tight = 1usize << 30;
        let tight_plan = Qwen4CapacityPlan::estimate_with_host_budget(
            &cfg,
            &inputs,
            fp8_host_bytes_per_layer,
            Some(tight),
        );
        assert!(tight_plan.streams < 128);
        assert!(tight_plan.streams >= 1);
        assert!(tight_plan.total_host_kv_bytes <= tight);
    }

    #[test]
    fn parses_linux_meminfo_available_and_computes_default_budget() {
        let sample = "MemTotal:       131072000 kB\nMemFree:        10000000 kB\nMemAvailable:   67108864 kB\n";
        let avail = parse_meminfo_available_bytes(sample).expect("parse MemAvailable");
        assert_eq!(avail, 64usize << 30);
        assert_eq!(
            Qwen4CapacityPlan::default_host_kv_budget(avail),
            48usize << 30
        );
        assert_eq!(
            Qwen4CapacityPlan::default_host_kv_budget(8usize << 30),
            4usize << 30
        );
    }
}
