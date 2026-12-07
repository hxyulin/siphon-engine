//! Qwen 4 MoE (`qwen4_moe`) configuration and host-side VRAM/context planning.

pub use crate::qwen4::{Qwen4Config, Qwen4LayerType, Qwen4RopeParameters, TokenIdOrList};

/// Default byte width of each Gated DeltaNet recurrent-state element (FP16).
pub const DEFAULT_GDN_STATE_ELEM_BYTES: usize = 2;

/// Maximum concurrent request slots supported by the Qwen 4 CUDA backend.
pub const MAX_QWEN4_STREAMS: usize = 64;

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

    /// Sizes concurrent streams and per-slot context capacity to fit within `inputs.available_vram`.
    #[must_use]
    pub fn estimate(config: &Qwen4Config, inputs: &Qwen4PlanInputs) -> Self {
        let avail = inputs
            .available_vram
            .saturating_sub(inputs.margin.saturating_add(inputs.scratch_reserve));
        let fixed_per_slot = Self::fixed_per_slot_bytes(config, inputs.gdn_state_elem_bytes);
        let qsa_layers = config.num_full_attention_layers();
        let qsa_bytes_per_pos = qsa_layers * inputs.kv_vram_bytes_per_pos_per_layer;
        let shared_bytes_per_pos =
            usize::from(inputs.has_mtp) * inputs.kv_vram_bytes_per_pos_per_layer + 64;

        let requested_streams = inputs.requested_streams.clamp(1, MAX_QWEN4_STREAMS);
        let min_cap = inputs
            .requested_capacity
            .map_or(2048, |c| c.clamp(2048, 8192));
        let mut streams = requested_streams;
        while streams > 1 {
            let need = fixed_per_slot * streams
                + (qsa_bytes_per_pos * streams + shared_bytes_per_pos) * min_cap;
            if need <= avail {
                break;
            }
            streams -= 1;
        }
        let avail_for_kv = avail.saturating_sub(fixed_per_slot * streams.saturating_sub(1));
        let bytes_per_pos = qsa_bytes_per_pos * streams + shared_bytes_per_pos;
        let max_affordable = avail_for_kv / bytes_per_pos.max(1);
        let target_cap = inputs.requested_capacity.map_or_else(
            || max_affordable.min(inputs.default_cap_limit),
            |c| c.min(max_affordable),
        );
        let capacity = target_cap.clamp(2048, config.max_position_embeddings);
        Self {
            streams,
            capacity,
            fixed_per_slot,
            qsa_bytes_per_pos,
        }
    }
}
