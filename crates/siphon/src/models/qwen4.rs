//! Qwen 4 MoE (`qwen4_moe`) configuration and host-side VRAM/context planning.

pub use crate::qwen4::{Qwen4Config, Qwen4LayerType, Qwen4RopeParameters, TokenIdOrList};

/// Default byte width of each Gated DeltaNet recurrent-state element (FP16).
pub const DEFAULT_GDN_STATE_ELEM_BYTES: usize = 2;

/// Maximum concurrent request slots supported by the Qwen 4 CUDA backend.
pub const MAX_QWEN4_STREAMS: usize = 256;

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

/// Reads currently available host RAM (`MemAvailable` on Linux, `GlobalMemoryStatusEx` on Windows).
///
/// Returns `None` on unsupported platforms or if the OS query fails.
#[must_use]
pub fn available_host_ram_bytes() -> Option<usize> {
    #[cfg(target_os = "linux")]
    {
        let text = std::fs::read_to_string("/proc/meminfo").ok()?;
        parse_meminfo_available_bytes(&text)
    }
    #[cfg(target_os = "windows")]
    {
        #[repr(C)]
        struct MemoryStatusEx {
            dw_length: u32,
            dw_memory_load: u32,
            ull_total_phys: u64,
            ull_avail_phys: u64,
            ull_total_page_file: u64,
            ull_avail_page_file: u64,
            ull_total_virtual: u64,
            ull_avail_virtual: u64,
            ull_avail_extended_virtual: u64,
        }
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
        }
        let mut status = MemoryStatusEx {
            dw_length: u32::try_from(size_of::<MemoryStatusEx>()).ok()?,
            dw_memory_load: 0,
            ull_total_phys: 0,
            ull_avail_phys: 0,
            ull_total_page_file: 0,
            ull_avail_page_file: 0,
            ull_total_virtual: 0,
            ull_avail_virtual: 0,
            ull_avail_extended_virtual: 0,
        };
        // SAFETY: `status` is initialized with `dw_length == size_of::<MemoryStatusEx>()`,
        // which is the sole precondition of Win32 `GlobalMemoryStatusEx`.
        let ok = unsafe { GlobalMemoryStatusEx(&raw mut status) };
        if ok == 0 {
            return None;
        }
        usize::try_from(status.ull_avail_phys).ok()
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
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
        let state_bytes = if gdn_state_elem_bytes == 1 {
            // FP8 recurrent state stores E4M3 elements plus 1 FP32 scale per value column (`key_dim`).
            state_elems + (state_elems / config.linear_key_head_dim.max(1)) * 4
        } else {
            state_elems * gdn_state_elem_bytes
        };
        gdn_layers
            * ((config.linear_conv_kernel_dim.saturating_sub(1)) * config.linear_conv_dim() * 2
                + state_bytes)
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

/// Computed stream count, per-slot max context, and shared GPU/host VMM page-pool sizes for
/// a pooled multi-stream Qwen 4 deployment (`streams > 1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Qwen4PooledPlan {
    /// Admitted concurrent stream count (`<= requested_streams`).
    pub streams: usize,
    /// Maximum context length per individual stream (up to `max_position_embeddings`).
    pub slot_capacity: usize,
    /// Total pooled KV capacity across all active streams combined (in tokens).
    pub pooled_tokens: usize,
    /// Fixed per-slot state VRAM (GDN conv + recurrent state + PLE conv) in bytes.
    pub fixed_per_slot: usize,
    /// Variable per-slot QSA VRAM bytes per token position (compressed indexer + optional GPU KV).
    pub qsa_vram_bytes_per_pos: usize,
    /// GPU VMM page pool budget in pages of `gpu_page_bytes`.
    pub gpu_pool_pages: usize,
    /// GPU VMM page pool budget in bytes (`gpu_pool_pages * gpu_page_bytes`).
    pub gpu_pool_bytes: usize,
    /// Host VMM page pool budget in pages of `host_page_bytes` (`0` for GPU-resident KV).
    pub host_pool_pages: usize,
    /// Host VMM page pool budget in bytes (`host_pool_pages * host_page_bytes`).
    pub host_pool_bytes: usize,
}

impl Qwen4PooledPlan {
    /// Default CUDA VMM allocation granularity (`2 MiB`) used by offline planning (`siphon plan`).
    pub const DEFAULT_PAGE_BYTES: usize = 2 << 20;

    fn tokens_in_budget(
        budget_bytes: usize,
        qsa_per_pos: usize,
        mtp_per_pos: usize,
        max_slot_cap: usize,
        max_total_tokens: usize,
    ) -> usize {
        if qsa_per_pos == 0 {
            return max_total_tokens;
        }
        let slot0_rate = qsa_per_pos.saturating_add(mtp_per_pos);
        let slot0_full = max_slot_cap.saturating_mul(slot0_rate);
        let tokens = if budget_bytes <= slot0_full {
            budget_bytes / slot0_rate.max(1)
        } else {
            let mtp_bytes = max_slot_cap.saturating_mul(mtp_per_pos);
            budget_bytes.saturating_sub(mtp_bytes) / qsa_per_pos
        };
        tokens.min(max_total_tokens)
    }

    /// Sizes concurrent streams, per-slot max context, and shared GPU/host VMM page pools.
    ///
    /// Unlike [`Qwen4CapacityPlan::estimate_with_host_budget`], physical KV and compressed-indexer
    /// pages are shared dynamically across active slots, so any single stream can grow up to
    /// `slot_capacity` (`<= 1M`) while total active tokens across all streams share
    /// `pooled_tokens` (e.g., `8M+` tokens across 16–32 streams on 64–128 GiB host RAM).
    #[must_use]
    pub fn estimate(
        config: &Qwen4Config,
        inputs: &Qwen4PlanInputs,
        kv_host_bytes_per_pos_per_layer: usize,
        host_ram_budget: Option<usize>,
        gpu_page_bytes: usize,
        host_page_bytes: usize,
    ) -> Self {
        let gpu_page = gpu_page_bytes.max(1);
        let host_page = host_page_bytes.max(1);
        let avail_vram = inputs
            .available_vram
            .saturating_sub(inputs.margin.saturating_add(inputs.scratch_reserve));
        let fixed_per_slot =
            Qwen4CapacityPlan::fixed_per_slot_bytes(config, inputs.gdn_state_elem_bytes);
        let qsa_layers = config.num_full_attention_layers();
        let qsa_vram_bytes_per_pos =
            qsa_layers.saturating_mul(inputs.kv_vram_bytes_per_pos_per_layer);
        let mtp_vram_per_pos =
            usize::from(inputs.has_mtp).saturating_mul(inputs.kv_vram_bytes_per_pos_per_layer);
        let qsa_host_bytes_per_pos = qsa_layers.saturating_mul(kv_host_bytes_per_pos_per_layer);
        let mtp_host_per_pos =
            usize::from(inputs.has_mtp).saturating_mul(kv_host_bytes_per_pos_per_layer);

        let requested_streams = inputs.requested_streams.clamp(1, MAX_QWEN4_STREAMS);
        let requested_cap = inputs
            .requested_capacity
            .unwrap_or(config.max_position_embeddings)
            .clamp(2048, config.max_position_embeddings);

        // Minimum GPU pool needed to map at least 1 page per QSA (+ optional MTP) buffer:
        // host-KV puts only `k_comp_cache` (1 buffer/layer) on GPU; GPU-resident KV adds up to
        // 4 KV buffers/layer (`k_q`, `v_q`, `k_s`, `v_s`) for 5 buffers/layer total.
        let gpu_bufs_per_layer = if qsa_host_bytes_per_pos > 0 { 1 } else { 5 };
        let min_gpu_layers = qsa_layers.saturating_add(usize::from(inputs.has_mtp));
        let min_gpu_pool = min_gpu_layers
            .saturating_mul(gpu_bufs_per_layer)
            .saturating_mul(gpu_page);

        let mut streams = requested_streams;
        while streams > 1 {
            let need_vram = fixed_per_slot
                .saturating_mul(streams)
                .saturating_add(min_gpu_pool);
            if need_vram <= avail_vram {
                break;
            }
            streams -= 1;
        }

        let max_total_tokens = streams.saturating_mul(requested_cap);
        let avail_for_gpu_pool = avail_vram.saturating_sub(fixed_per_slot.saturating_mul(streams));
        let max_needed_gpu_bytes = qsa_vram_bytes_per_pos
            .saturating_mul(max_total_tokens)
            .saturating_add(mtp_vram_per_pos.saturating_mul(requested_cap))
            .saturating_add(
                // One page per GPU buffer per layer per stream rounding slack so active streams
                // never starve on 2 MiB boundaries when near full utilization.
                streams
                    .saturating_mul(qsa_layers)
                    .saturating_add(usize::from(inputs.has_mtp))
                    .saturating_mul(gpu_bufs_per_layer)
                    .saturating_mul(gpu_page),
            );
        let gpu_pool_pages = avail_for_gpu_pool.min(max_needed_gpu_bytes) / gpu_page;
        let gpu_pool_bytes = gpu_pool_pages.saturating_mul(gpu_page);

        let gpu_tokens = Self::tokens_in_budget(
            gpu_pool_bytes,
            qsa_vram_bytes_per_pos,
            mtp_vram_per_pos,
            requested_cap,
            max_total_tokens,
        );

        let (host_pool_pages, host_pool_bytes, host_tokens) = if qsa_host_bytes_per_pos > 0 {
            // Up to 4 buffers per QSA layer (k_q, v_q, k_s, v_s) page-alignment slack per stream.
            let max_needed_host_bytes = qsa_host_bytes_per_pos
                .saturating_mul(max_total_tokens)
                .saturating_add(mtp_host_per_pos.saturating_mul(requested_cap))
                .saturating_add(
                    streams
                        .saturating_mul(qsa_layers)
                        .saturating_add(usize::from(inputs.has_mtp))
                        .saturating_mul(4)
                        .saturating_mul(host_page),
                );
            let budget = host_ram_budget.unwrap_or(max_needed_host_bytes);
            let pages = budget.min(max_needed_host_bytes) / host_page;
            let bytes = pages.saturating_mul(host_page);
            let tokens = Self::tokens_in_budget(
                bytes,
                qsa_host_bytes_per_pos,
                mtp_host_per_pos,
                requested_cap,
                max_total_tokens,
            );
            (pages, bytes, tokens)
        } else {
            (0, 0, max_total_tokens)
        };

        let pooled_tokens = gpu_tokens.min(host_tokens).min(max_total_tokens);
        let slot_capacity = requested_cap
            .min(pooled_tokens)
            .clamp(2048, config.max_position_embeddings);

        Self {
            streams,
            slot_capacity,
            pooled_tokens,
            fixed_per_slot,
            qsa_vram_bytes_per_pos,
            gpu_pool_pages,
            gpu_pool_bytes,
            host_pool_pages,
            host_pool_bytes,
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
    fn admits_up_to_256_streams_when_vram_allows() {
        let cfg = test_qwen4_config();
        let plan = Qwen4CapacityPlan::estimate(
            &cfg,
            &Qwen4PlanInputs {
                available_vram: 64usize << 30,
                margin: 256usize << 20,
                scratch_reserve: 640usize << 20,
                requested_streams: 512,
                requested_capacity: Some(8192),
                has_mtp: true,
                kv_vram_bytes_per_pos_per_layer: 64,
                default_cap_limit: 524_288,
                gdn_state_elem_bytes: DEFAULT_GDN_STATE_ELEM_BYTES,
            },
        );
        assert_eq!(plan.streams, 256);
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

    #[test]
    fn pooled_plan_reaches_8m_plus_tokens_on_32gb_gpu_and_64gb_ram() {
        let cfg = test_qwen4_config();
        let nvfp4_host_per_layer = 2 * cfg.num_key_value_heads * (cfg.head_dim / 2)
            + 2 * cfg.num_key_value_heads * (cfg.head_dim / 32) * 2;
        assert_eq!(nvfp4_host_per_layer, 576);
        let inputs = Qwen4PlanInputs {
            // RTX 5090 ~11.5 GiB free after weights
            available_vram: (11usize << 30) + (512usize << 20),
            margin: 256usize << 20,
            scratch_reserve: 960usize << 20,
            requested_streams: 32,
            requested_capacity: None,
            has_mtp: true,
            kv_vram_bytes_per_pos_per_layer: 64,
            default_cap_limit: 524_288,
            gdn_state_elem_bytes: DEFAULT_GDN_STATE_ELEM_BYTES,
        };
        let plan = Qwen4PooledPlan::estimate(
            &cfg,
            &inputs,
            nvfp4_host_per_layer,
            Some(48usize << 30),
            Qwen4PooledPlan::DEFAULT_PAGE_BYTES,
            Qwen4PooledPlan::DEFAULT_PAGE_BYTES,
        );
        assert_eq!(plan.streams, 32);
        assert_eq!(plan.slot_capacity, 1_048_576);
        assert!(
            plan.pooled_tokens > 8_200_000,
            "expected >8.2M pooled tokens on 32 GiB GPU + 64 GiB RAM, got {}",
            plan.pooled_tokens
        );
        assert!(plan.host_pool_bytes <= (48usize << 30));
    }

    #[test]
    fn pooled_plan_allows_full_1m_solo_stream_within_24gb_gpu_multi_stream_pool() {
        let cfg = test_qwen4_config();
        let nvfp4_host_per_layer = 576;
        let inputs = Qwen4PlanInputs {
            // 24 GiB desktop GPU with ~3.5 GiB free after weights
            available_vram: (3usize << 30) + (512usize << 20),
            margin: 256usize << 20,
            scratch_reserve: 512usize << 20,
            requested_streams: 16,
            requested_capacity: None,
            has_mtp: false,
            kv_vram_bytes_per_pos_per_layer: 64,
            default_cap_limit: 524_288,
            gdn_state_elem_bytes: DEFAULT_GDN_STATE_ELEM_BYTES,
        };
        let plan = Qwen4PooledPlan::estimate(
            &cfg,
            &inputs,
            nvfp4_host_per_layer,
            Some(22usize << 30),
            Qwen4PooledPlan::DEFAULT_PAGE_BYTES,
            Qwen4PooledPlan::DEFAULT_PAGE_BYTES,
        );
        assert_eq!(plan.streams, 16);
        assert_eq!(plan.slot_capacity, 1_048_576);
        assert!(
            plan.pooled_tokens > 3_500_000,
            "expected >3.5M pooled tokens on 24 GiB GPU + 32 GiB RAM, got {}",
            plan.pooled_tokens
        );
    }

    #[test]
    fn fp8_gdn_fixed_per_slot_includes_per_column_scales_and_256_streams() {
        let cfg = test_qwen4_config();
        let fp16_slot = Qwen4CapacityPlan::fixed_per_slot_bytes(&cfg, 2);
        let fp8_slot = Qwen4CapacityPlan::fixed_per_slot_bytes(&cfg, 1);
        let state_elems =
            cfg.linear_num_value_heads * cfg.linear_key_head_dim * cfg.linear_value_head_dim;
        let scale_bytes = cfg.num_linear_attention_layers() * (state_elems / 128) * 4;
        assert_eq!(
            fp16_slot - fp8_slot,
            cfg.num_linear_attention_layers() * state_elems - scale_bytes
        );
        assert_eq!(MAX_QWEN4_STREAMS, 256);

        // Verify 256 streams with FP8 GDN state + FP8 indexer (`33 B/tok/layer`) unlocks ~2x
        // higher GPU indexer capacity than BF16 indexer (`64 B/tok/layer`).
        let base_inputs = Qwen4PlanInputs {
            available_vram: (11usize << 30) + (512usize << 20),
            margin: 256usize << 20,
            scratch_reserve: 512usize << 20,
            requested_streams: 256,
            requested_capacity: None,
            has_mtp: false,
            kv_vram_bytes_per_pos_per_layer: 64,
            default_cap_limit: 1_048_576,
            gdn_state_elem_bytes: 1,
        };
        let bf16_idx = Qwen4PooledPlan::estimate(
            &cfg,
            &base_inputs,
            576,
            None,
            Qwen4PooledPlan::DEFAULT_PAGE_BYTES,
            Qwen4PooledPlan::DEFAULT_PAGE_BYTES,
        );
        let fp8_idx = Qwen4PooledPlan::estimate(
            &cfg,
            &Qwen4PlanInputs {
                kv_vram_bytes_per_pos_per_layer: 33,
                ..base_inputs
            },
            576,
            None,
            Qwen4PooledPlan::DEFAULT_PAGE_BYTES,
            Qwen4PooledPlan::DEFAULT_PAGE_BYTES,
        );
        assert_eq!(bf16_idx.streams, 256);
        assert_eq!(fp8_idx.streams, 256);
        assert!(
            fp8_idx.pooled_tokens > (bf16_idx.pooled_tokens * 19) / 10,
            "FP8 indexer should nearly double GPU-bound pooled tokens: bf16={} fp8={}",
            bf16_idx.pooled_tokens,
            fp8_idx.pooled_tokens
        );
    }

    #[cfg(any(target_os = "linux", target_os = "windows"))]
    #[test]
    fn available_host_ram_reports_positive_bytes() {
        let bytes = available_host_ram_bytes().expect("host RAM query should succeed");
        assert!(bytes > (64usize << 20), "unexpectedly low RAM: {bytes}");
    }
}
