//! Unified-memory FP16 KV cache for native Apple Silicon Metal transformer inference.
//!
//! Layout for both `k_cache` and `v_cache`:
//! `[max_batch, num_layers, num_kv_heads, capacity, head_dim]` (head-major so all cached positions
//! for a given KV head are contiguous in memory) stored as IEEE 754 `half` (`f16`, 2 bytes/element)
//! inside `MTLResourceStorageModeShared` buffers.

use anyhow::{Context as _, ensure};

/// Element size in bytes for the FP16 KV cache.
pub const KV_ELEM_BYTES: usize = 2;

/// Static geometry of a batched FP16 KV cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvCacheLayout {
    /// Maximum concurrent request slots.
    pub max_batch: usize,
    /// Number of transformer decoder layers.
    pub num_layers: usize,
    /// Maximum cached token positions per slot.
    pub capacity: usize,
    /// Number of key/value attention heads per layer.
    pub num_kv_heads: usize,
    /// Width of each attention head.
    pub head_dim: usize,
}

impl KvCacheLayout {
    /// Validates and constructs a new [`KvCacheLayout`].
    pub fn new(
        max_batch: usize,
        num_layers: usize,
        capacity: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> anyhow::Result<Self> {
        ensure!(max_batch > 0, "KV cache max_batch must be positive");
        ensure!(num_layers > 0, "KV cache num_layers must be positive");
        ensure!(capacity > 0, "KV cache capacity must be positive");
        ensure!(num_kv_heads > 0, "KV cache num_kv_heads must be positive");
        ensure!(head_dim > 0, "KV cache head_dim must be positive");
        let layout = Self {
            max_batch,
            num_layers,
            capacity,
            num_kv_heads,
            head_dim,
        };
        let _ = layout.total_bytes()?;
        Ok(layout)
    }

    /// Number of `f16` elements stored in one cache tensor (`k_cache` or `v_cache`).
    pub fn elems_per_tensor(&self) -> anyhow::Result<usize> {
        self.max_batch
            .checked_mul(self.num_layers)
            .and_then(|v| v.checked_mul(self.capacity))
            .and_then(|v| v.checked_mul(self.num_kv_heads))
            .and_then(|v| v.checked_mul(self.head_dim))
            .context("KV cache element count overflow")
    }

    /// Byte size of one cache tensor (`k_cache` or `v_cache`).
    pub fn bytes_per_tensor(&self) -> anyhow::Result<usize> {
        self.elems_per_tensor()?
            .checked_mul(KV_ELEM_BYTES)
            .context("KV cache byte size overflow")
    }

    /// Combined byte size of both `k_cache` and `v_cache`.
    pub fn total_bytes(&self) -> anyhow::Result<usize> {
        self.bytes_per_tensor()?
            .checked_mul(2)
            .context("KV cache total byte size overflow")
    }
}

#[cfg(target_os = "macos")]
mod macos {
    use std::ffi::c_void;

    use anyhow::{Context as _, ensure};

    use super::KvCacheLayout;
    use crate::ffi::{MetalBuffer, MetalDevice};

    /// Unified-memory FP16 KV cache allocated in `MTLResourceStorageModeShared`.
    pub struct MetalKvCache {
        layout: KvCacheLayout,
        k_cache: MetalBuffer,
        v_cache: MetalBuffer,
        positions: Vec<usize>,
    }

    impl MetalKvCache {
        /// Allocates unified-memory `k_cache` and `v_cache` buffers matching `layout`.
        pub fn new(device: &MetalDevice, layout: KvCacheLayout) -> anyhow::Result<Self> {
            let info = device.info()?;
            let bytes_each = layout.bytes_per_tensor()?;
            let max_buf = usize::try_from(info.max_buffer_length).unwrap_or(usize::MAX);
            ensure!(
                bytes_each <= max_buf,
                "KV cache buffer ({:.2} GiB) exceeds Metal maxBufferLength ({:.2} GiB); reduce --context or --streams",
                bytes_each as f64 / (1024.0 * 1024.0 * 1024.0),
                max_buf as f64 / (1024.0 * 1024.0 * 1024.0),
            );
            let k_cache = device
                .new_shared_buffer(bytes_each)
                .with_context(|| format!("allocating Metal K cache ({bytes_each} bytes)"))?;
            let v_cache = device
                .new_shared_buffer(bytes_each)
                .with_context(|| format!("allocating Metal V cache ({bytes_each} bytes)"))?;
            Ok(Self {
                layout,
                k_cache,
                v_cache,
                positions: vec![0; layout.max_batch],
            })
        }

        /// Static KV cache geometry.
        #[must_use]
        pub const fn layout(&self) -> KvCacheLayout {
            self.layout
        }

        /// Combined bytes allocated across `k_cache` and `v_cache`.
        #[must_use]
        pub const fn total_bytes(&self) -> usize {
            self.k_cache.byte_len() + self.v_cache.byte_len()
        }

        /// Raw `MTLBuffer` handle for `k_cache`.
        #[must_use]
        pub const fn k_handle(&self) -> *mut c_void {
            self.k_cache.raw_handle()
        }

        /// Raw `MTLBuffer` handle for `v_cache`.
        #[must_use]
        pub const fn v_handle(&self) -> *mut c_void {
            self.v_cache.raw_handle()
        }

        /// Current cached sequence length for `slot`.
        #[must_use]
        pub fn position(&self, slot: usize) -> usize {
            self.positions.get(slot).copied().unwrap_or(0)
        }

        /// Updates the cached sequence length for `slot`.
        pub fn set_position(&mut self, slot: usize, pos: usize) {
            if let Some(p) = self.positions.get_mut(slot) {
                *p = pos;
            }
        }

        /// Resets `slot` back to position `0`.
        pub fn reset_slot(&mut self, slot: usize) {
            self.set_position(slot, 0);
        }
    }
}

#[cfg(target_os = "macos")]
pub use macos::MetalKvCache;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kv_cache_layout_sizing_matches_formula() {
        let layout = KvCacheLayout::new(4, 32, 2048, 8, 128).unwrap();
        // 4 * 32 * 2048 * 8 * 128 * 2 bytes = 536,870,912 B per cache, 1 GiB total.
        assert_eq!(layout.bytes_per_tensor().unwrap(), 536_870_912);
        assert_eq!(layout.total_bytes().unwrap(), 1_073_741_824);
    }
}
