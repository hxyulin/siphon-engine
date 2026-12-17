//! Qwen 4 KV cache, GDN recurrent state, QSA indexer cache, and PLE state buffers.

use super::*;

/// Storage format and residency for Qwen 4 QSA key/value caches.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Qwen4KvMode {
    /// Unquantized BF16 K/V caches in GPU VRAM (`20.0 KiB/tok` across 10 QSA layers).
    #[default]
    Bf16,
    /// Per-32-element group FP8-E4M3 K/V caches in GPU VRAM (`10.625 KiB/tok` across 10 layers).
    Fp8,
    /// Per-32-element group FP8-E4M3 K/V caches in page-locked, device-mapped host RAM
    /// (`0` GPU VRAM for K/V; only the compressed indexer cache stays on GPU at `0.625 KiB/tok`).
    /// Because QSA sparse attention attends only to 2,048 selected tokens/layer, decode reads
    /// ~21 MiB over PCIe 4.0 even at 512K context.
    Fp8Host,
    /// Per-32-element group NVFP4 (4-bit E2M1) K/V caches in page-locked, device-mapped host RAM
    /// (`0` GPU VRAM for K/V; `5.625 KiB/tok` host RAM vs `10.625 KiB/tok` for FP8 — cutting both
    /// host RAM and PCIe transfer traffic nearly in half on Gen4 x16 GPUs such as RTX 4090).
    Nvfp4Host,
}

impl Qwen4KvMode {
    /// Short human-readable label for logs and benchmarks.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Fp8 => "fp8",
            Self::Fp8Host => "fp8-host",
            Self::Nvfp4Host => "nvfp4-host",
        }
    }

    /// GPU VRAM bytes consumed per sequence position per QSA layer (including BF16 compressed indexer keys).
    #[must_use]
    pub const fn vram_bytes_per_pos_per_layer(self, cfg: &Qwen4Config) -> usize {
        self.vram_bytes_per_pos_per_layer_with_indexer(cfg, Qwen4IndexerMode::Bf16)
    }

    /// GPU VRAM bytes consumed per sequence position per QSA layer for a specific [`Qwen4IndexerMode`].
    #[must_use]
    pub const fn vram_bytes_per_pos_per_layer_with_indexer(
        self,
        cfg: &Qwen4Config,
        indexer_mode: Qwen4IndexerMode,
    ) -> usize {
        let idx = indexer_mode.bytes_per_pos_per_layer(cfg);
        let kv = match self {
            Self::Bf16 => 2 * cfg.num_key_value_heads * cfg.head_dim * 2,
            Self::Fp8 => 2 * cfg.num_key_value_heads * (cfg.head_dim + (cfg.head_dim / 32) * 2),
            Self::Fp8Host | Self::Nvfp4Host => 0,
        };
        kv + idx
    }

    /// Pinned host RAM bytes consumed per sequence position per QSA layer.
    #[must_use]
    pub const fn host_bytes_per_pos_per_layer(self, cfg: &Qwen4Config) -> usize {
        match self {
            Self::Bf16 | Self::Fp8 => 0,
            Self::Fp8Host => 2 * cfg.num_key_value_heads * (cfg.head_dim + (cfg.head_dim / 32) * 2),
            Self::Nvfp4Host => {
                2 * cfg.num_key_value_heads * (cfg.head_dim / 2 + (cfg.head_dim / 32) * 2)
            }
        }
    }
}

/// Shared CUDA VMM page pools backing dynamically mapped Qwen 4 KV caches and compressed
/// indexer keys across concurrent slots.
#[derive(Debug, Clone)]
pub struct Qwen4KvPools {
    /// Device VRAM page pool backing `k_comp_cache` (and GPU-resident KV for `bf16` / `fp8`).
    pub gpu: PagePool,
    /// Optional host-pinned VMM page pool backing `fp8-host` / `nvfp4-host` KV caches.
    pub host: Option<PagePool>,
}

/// Device, UVA host-mapped, or VMM-pooled buffer exposing a fixed [`CudaSlice`] view.
#[derive(Debug)]
pub(super) enum KvBuf<T> {
    Device(CudaSlice<T>),
    Host(HostMapped<T>),
    Pooled {
        view: ManuallyDrop<CudaSlice<T>>,
        pooled: Pooled,
    },
}

impl<T> KvBuf<T> {
    pub(super) fn alloc_device(stream: &Arc<CudaStream>, len: usize) -> anyhow::Result<Self>
    where
        T: DeviceRepr + ValidAsZeroBits,
    {
        Ok(Self::Device(stream.alloc_zeros::<T>(len)?))
    }

    pub(super) fn alloc_host(stream: &Arc<CudaStream>, len: usize) -> anyhow::Result<Self>
    where
        T: DeviceRepr + ValidAsZeroBits + Copy,
    {
        Ok(Self::Host(HostMapped::alloc_zeros(stream, len)?))
    }

    pub(super) fn reserve_pooled(
        stream: &Arc<CudaStream>,
        pool: &PagePool,
        len: usize,
    ) -> anyhow::Result<Self> {
        let bytes = len
            .checked_mul(std::mem::size_of::<T>())
            .context("pooled KV buffer byte size overflow")?;
        let pooled = Pooled::reserve(pool, bytes)?;
        // SAFETY: `pooled.ptr()` starts a fixed VMM reservation of at least `bytes` that lives
        // for the lifetime of `KvBuf::Pooled`. `ManuallyDrop` ensures `cudarc` never calls
        // `cuMemFree` on it; callers map pages up to the active position before launching kernels.
        let view = unsafe { stream.upgrade_device_ptr::<T>(pooled.ptr(), len) };
        Ok(Self::Pooled {
            view: ManuallyDrop::new(view),
            pooled,
        })
    }

    pub(super) fn pages_to(&self, elem_count: usize) -> usize {
        match self {
            Self::Pooled { pooled, .. } => {
                pooled.pages_to(elem_count.saturating_mul(std::mem::size_of::<T>()))
            }
            Self::Device(_) | Self::Host(_) => 0,
        }
    }

    pub(super) fn ensure_mapped(
        &mut self,
        elem_count: usize,
        zero: bool,
        stream: &CudaStream,
    ) -> anyhow::Result<()> {
        if let Self::Pooled { pooled, .. } = self {
            let bytes = elem_count.saturating_mul(std::mem::size_of::<T>());
            if zero {
                pooled.map_to(bytes, stream)?;
            } else {
                let _ = pooled.map_to_uninit(bytes)?;
            }
        }
        Ok(())
    }

    pub(super) fn mapped_pages(&self) -> usize {
        match self {
            Self::Pooled { pooled, .. } => pooled.pages().len(),
            Self::Device(_) | Self::Host(_) => 0,
        }
    }

    pub(super) fn unmap_all(&mut self) -> anyhow::Result<()> {
        if let Self::Pooled { pooled, .. } = self {
            pooled.unmap_from(0)?;
        }
        Ok(())
    }
}

impl<T> Deref for KvBuf<T> {
    type Target = CudaSlice<T>;

    fn deref(&self) -> &Self::Target {
        match self {
            Self::Device(s) => s,
            Self::Host(h) => h.slice(),
            Self::Pooled { view, .. } => view,
        }
    }
}

impl<T> DerefMut for KvBuf<T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        match self {
            Self::Device(s) => s,
            Self::Host(h) => h.slice_mut(),
            Self::Pooled { view, .. } => view,
        }
    }
}

#[derive(Debug)]
pub(super) enum QsaKvCache {
    Bf16 {
        k: KvBuf<bf16>,
        v: KvBuf<bf16>,
    },
    Fp8Gpu {
        k_q: KvBuf<u8>,
        k_s: KvBuf<bf16>,
        v_q: KvBuf<u8>,
        v_s: KvBuf<bf16>,
    },
    Fp8Host {
        k_q: KvBuf<u8>,
        k_s: KvBuf<bf16>,
        v_q: KvBuf<u8>,
        v_s: KvBuf<bf16>,
    },
    Nvfp4Host {
        k_q: KvBuf<u8>,
        k_s: KvBuf<bf16>,
        v_q: KvBuf<u8>,
        v_s: KvBuf<bf16>,
    },
}

impl QsaKvCache {
    pub(super) fn alloc(
        stream: &Arc<CudaStream>,
        capacity: usize,
        cfg: &Qwen4Config,
        mode: Qwen4KvMode,
        pools: Option<&Qwen4KvPools>,
    ) -> anyhow::Result<Self> {
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let scale_dim = cfg.num_key_value_heads * (cfg.head_dim / 32);
        match mode {
            Qwen4KvMode::Bf16 => {
                if let Some(p) = pools {
                    Ok(Self::Bf16 {
                        k: KvBuf::reserve_pooled(stream, &p.gpu, capacity * kv_dim)?,
                        v: KvBuf::reserve_pooled(stream, &p.gpu, capacity * kv_dim)?,
                    })
                } else {
                    Ok(Self::Bf16 {
                        k: KvBuf::alloc_device(stream, capacity * kv_dim)?,
                        v: KvBuf::alloc_device(stream, capacity * kv_dim)?,
                    })
                }
            }
            Qwen4KvMode::Fp8 => {
                if let Some(p) = pools {
                    Ok(Self::Fp8Gpu {
                        k_q: KvBuf::reserve_pooled(stream, &p.gpu, capacity * kv_dim)?,
                        k_s: KvBuf::reserve_pooled(stream, &p.gpu, capacity * scale_dim)?,
                        v_q: KvBuf::reserve_pooled(stream, &p.gpu, capacity * kv_dim)?,
                        v_s: KvBuf::reserve_pooled(stream, &p.gpu, capacity * scale_dim)?,
                    })
                } else {
                    Ok(Self::Fp8Gpu {
                        k_q: KvBuf::alloc_device(stream, capacity * kv_dim)?,
                        k_s: KvBuf::alloc_device(stream, capacity * scale_dim)?,
                        v_q: KvBuf::alloc_device(stream, capacity * kv_dim)?,
                        v_s: KvBuf::alloc_device(stream, capacity * scale_dim)?,
                    })
                }
            }
            Qwen4KvMode::Fp8Host => {
                if let Some(hp) = pools.and_then(|p| p.host.as_ref()) {
                    Ok(Self::Fp8Host {
                        k_q: KvBuf::reserve_pooled(stream, hp, capacity * kv_dim)?,
                        k_s: KvBuf::reserve_pooled(stream, hp, capacity * scale_dim)?,
                        v_q: KvBuf::reserve_pooled(stream, hp, capacity * kv_dim)?,
                        v_s: KvBuf::reserve_pooled(stream, hp, capacity * scale_dim)?,
                    })
                } else {
                    Ok(Self::Fp8Host {
                        k_q: KvBuf::alloc_host(stream, capacity * kv_dim)?,
                        k_s: KvBuf::alloc_host(stream, capacity * scale_dim)?,
                        v_q: KvBuf::alloc_host(stream, capacity * kv_dim)?,
                        v_s: KvBuf::alloc_host(stream, capacity * scale_dim)?,
                    })
                }
            }
            Qwen4KvMode::Nvfp4Host => {
                if let Some(hp) = pools.and_then(|p| p.host.as_ref()) {
                    Ok(Self::Nvfp4Host {
                        k_q: KvBuf::reserve_pooled(stream, hp, capacity * (kv_dim / 2))?,
                        k_s: KvBuf::reserve_pooled(stream, hp, capacity * scale_dim)?,
                        v_q: KvBuf::reserve_pooled(stream, hp, capacity * (kv_dim / 2))?,
                        v_s: KvBuf::reserve_pooled(stream, hp, capacity * scale_dim)?,
                    })
                } else {
                    Ok(Self::Nvfp4Host {
                        k_q: KvBuf::alloc_host(stream, capacity * (kv_dim / 2))?,
                        k_s: KvBuf::alloc_host(stream, capacity * scale_dim)?,
                        v_q: KvBuf::alloc_host(stream, capacity * (kv_dim / 2))?,
                        v_s: KvBuf::alloc_host(stream, capacity * scale_dim)?,
                    })
                }
            }
        }
    }

    pub(super) fn append_regions(
        &self,
        stream: &CudaStream,
        positions: usize,
        cfg: &Qwen4Config,
        out: &mut Vec<(u64, usize)>,
    ) {
        if positions == 0 {
            return;
        }
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let scale_dim = cfg.num_key_value_heads * (cfg.head_dim / 32);
        match self {
            Self::Bf16 { k, v } => {
                let bytes = positions * kv_dim * std::mem::size_of::<bf16>();
                out.push((k.device_ptr(stream).0, bytes));
                out.push((v.device_ptr(stream).0, bytes));
            }
            Self::Fp8Gpu { k_q, k_s, v_q, v_s } | Self::Fp8Host { k_q, k_s, v_q, v_s } => {
                let q_bytes = positions * kv_dim;
                let s_bytes = positions * scale_dim * std::mem::size_of::<bf16>();
                out.push((k_q.device_ptr(stream).0, q_bytes));
                out.push((k_s.device_ptr(stream).0, s_bytes));
                out.push((v_q.device_ptr(stream).0, q_bytes));
                out.push((v_s.device_ptr(stream).0, s_bytes));
            }
            Self::Nvfp4Host { k_q, k_s, v_q, v_s } => {
                let q_bytes = positions * (kv_dim / 2);
                let s_bytes = positions * scale_dim * std::mem::size_of::<bf16>();
                out.push((k_q.device_ptr(stream).0, q_bytes));
                out.push((k_s.device_ptr(stream).0, s_bytes));
                out.push((v_q.device_ptr(stream).0, q_bytes));
                out.push((v_s.device_ptr(stream).0, s_bytes));
            }
        }
    }

    pub(super) fn needed_pages(&self, positions: usize, cfg: &Qwen4Config) -> (usize, usize) {
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let scale_dim = cfg.num_key_value_heads * (cfg.head_dim / 32);
        match self {
            Self::Bf16 { k, v } => (
                k.pages_to(positions * kv_dim) + v.pages_to(positions * kv_dim),
                0,
            ),
            Self::Fp8Gpu { k_q, k_s, v_q, v_s } => (
                k_q.pages_to(positions * kv_dim)
                    + k_s.pages_to(positions * scale_dim)
                    + v_q.pages_to(positions * kv_dim)
                    + v_s.pages_to(positions * scale_dim),
                0,
            ),
            Self::Fp8Host { k_q, k_s, v_q, v_s } => (
                0,
                k_q.pages_to(positions * kv_dim)
                    + k_s.pages_to(positions * scale_dim)
                    + v_q.pages_to(positions * kv_dim)
                    + v_s.pages_to(positions * scale_dim),
            ),
            Self::Nvfp4Host { k_q, k_s, v_q, v_s } => (
                0,
                k_q.pages_to(positions * (kv_dim / 2))
                    + k_s.pages_to(positions * scale_dim)
                    + v_q.pages_to(positions * (kv_dim / 2))
                    + v_s.pages_to(positions * scale_dim),
            ),
        }
    }

    pub(super) fn ensure_mapped(
        &mut self,
        positions: usize,
        cfg: &Qwen4Config,
        stream: &CudaStream,
    ) -> anyhow::Result<()> {
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let scale_dim = cfg.num_key_value_heads * (cfg.head_dim / 32);
        match self {
            Self::Bf16 { k, v } => {
                k.ensure_mapped(positions * kv_dim, true, stream)?;
                v.ensure_mapped(positions * kv_dim, true, stream)?;
            }
            Self::Fp8Gpu { k_q, k_s, v_q, v_s } => {
                k_q.ensure_mapped(positions * kv_dim, true, stream)?;
                k_s.ensure_mapped(positions * scale_dim, true, stream)?;
                v_q.ensure_mapped(positions * kv_dim, true, stream)?;
                v_s.ensure_mapped(positions * scale_dim, true, stream)?;
            }
            Self::Fp8Host { k_q, k_s, v_q, v_s } => {
                k_q.ensure_mapped(positions * kv_dim, false, stream)?;
                k_s.ensure_mapped(positions * scale_dim, false, stream)?;
                v_q.ensure_mapped(positions * kv_dim, false, stream)?;
                v_s.ensure_mapped(positions * scale_dim, false, stream)?;
            }
            Self::Nvfp4Host { k_q, k_s, v_q, v_s } => {
                k_q.ensure_mapped(positions * (kv_dim / 2), false, stream)?;
                k_s.ensure_mapped(positions * scale_dim, false, stream)?;
                v_q.ensure_mapped(positions * (kv_dim / 2), false, stream)?;
                v_s.ensure_mapped(positions * scale_dim, false, stream)?;
            }
        }
        Ok(())
    }

    pub(super) fn mapped_pages(&self) -> (usize, usize) {
        match self {
            Self::Bf16 { k, v } => (k.mapped_pages() + v.mapped_pages(), 0),
            Self::Fp8Gpu { k_q, k_s, v_q, v_s } => (
                k_q.mapped_pages() + k_s.mapped_pages() + v_q.mapped_pages() + v_s.mapped_pages(),
                0,
            ),
            Self::Fp8Host { k_q, k_s, v_q, v_s } | Self::Nvfp4Host { k_q, k_s, v_q, v_s } => (
                0,
                k_q.mapped_pages() + k_s.mapped_pages() + v_q.mapped_pages() + v_s.mapped_pages(),
            ),
        }
    }

    pub(super) fn unmap_all(&mut self) -> anyhow::Result<()> {
        match self {
            Self::Bf16 { k, v } => {
                k.unmap_all()?;
                v.unmap_all()?;
            }
            Self::Fp8Gpu { k_q, k_s, v_q, v_s }
            | Self::Fp8Host { k_q, k_s, v_q, v_s }
            | Self::Nvfp4Host { k_q, k_s, v_q, v_s } => {
                k_q.unmap_all()?;
                k_s.unmap_all()?;
                v_q.unmap_all()?;
                v_s.unmap_all()?;
            }
        }
        Ok(())
    }

    pub(super) fn copy_slot(
        &mut self,
        stream: &Arc<CudaStream>,
        src_pos: usize,
        dst_pos: usize,
        cfg: &Qwen4Config,
    ) -> anyhow::Result<()> {
        if src_pos == dst_pos {
            return Ok(());
        }
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let scale_dim = cfg.num_key_value_heads * (cfg.head_dim / 32);
        match self {
            Self::Bf16 { k, v } => {
                let (k_src, k_dst) = (
                    src_pos * kv_dim..(src_pos + 1) * kv_dim,
                    dst_pos * kv_dim..(dst_pos + 1) * kv_dim,
                );
                let mut tmp = stream.alloc_zeros::<bf16>(kv_dim)?;
                stream.memcpy_dtod(&k.slice(k_src.clone()), &mut tmp)?;
                stream.memcpy_dtod(&tmp, &mut k.slice_mut(k_dst.clone()))?;
                stream.memcpy_dtod(&v.slice(k_src), &mut tmp)?;
                stream.memcpy_dtod(&tmp, &mut v.slice_mut(k_dst))?;
            }
            Self::Fp8Gpu { k_q, k_s, v_q, v_s } => {
                // `src_pos != dst_pos` guarantees non-overlapping slices!
                let src_kv = src_pos * kv_dim..(src_pos + 1) * kv_dim;
                let dst_kv = dst_pos * kv_dim..(dst_pos + 1) * kv_dim;
                let src_sc = src_pos * scale_dim..(src_pos + 1) * scale_dim;
                let dst_sc = dst_pos * scale_dim..(dst_pos + 1) * scale_dim;
                if src_pos < dst_pos {
                    let (a, mut b) = k_q.split_at_mut(dst_kv.start);
                    stream.memcpy_dtod(&a.slice(src_kv.clone()), &mut b.slice_mut(..kv_dim))?;
                    let (sa, mut sb) = k_s.split_at_mut(dst_sc.start);
                    stream
                        .memcpy_dtod(&sa.slice(src_sc.clone()), &mut sb.slice_mut(..scale_dim))?;
                    let (va, mut vb) = v_q.split_at_mut(dst_kv.start);
                    stream.memcpy_dtod(&va.slice(src_kv), &mut vb.slice_mut(..kv_dim))?;
                    let (vsa, mut vsb) = v_s.split_at_mut(dst_sc.start);
                    stream.memcpy_dtod(&vsa.slice(src_sc), &mut vsb.slice_mut(..scale_dim))?;
                } else {
                    let (mut a, b) = k_q.split_at_mut(src_kv.start);
                    stream.memcpy_dtod(&b.slice(..kv_dim), &mut a.slice_mut(dst_kv.clone()))?;
                    let (mut sa, sb) = k_s.split_at_mut(src_sc.start);
                    stream
                        .memcpy_dtod(&sb.slice(..scale_dim), &mut sa.slice_mut(dst_sc.clone()))?;
                    let (mut va, vb) = v_q.split_at_mut(src_kv.start);
                    stream.memcpy_dtod(&vb.slice(..kv_dim), &mut va.slice_mut(dst_kv))?;
                    let (mut vsa, vsb) = v_s.split_at_mut(src_sc.start);
                    stream.memcpy_dtod(&vsb.slice(..scale_dim), &mut vsa.slice_mut(dst_sc))?;
                }
            }
            Self::Fp8Host { .. } | Self::Nvfp4Host { .. } => {
                anyhow::bail!("tree leaf copy_slot is only supported for GPU KV caches");
            }
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "dispatches BF16, FP8, or NVFP4 QSA KV preparation uniformly"
    )]
    pub(super) fn prep_kv(
        &mut self,
        ops: &Qwen4Ops,
        stream: &Arc<CudaStream>,
        q_proj_out: &impl DeviceIn<bf16>,
        k_proj_out: &impl DeviceIn<bf16>,
        v_proj_out: &impl DeviceIn<bf16>,
        q_norm_w: &CudaSlice<bf16>,
        k_norm_w: &CudaSlice<bf16>,
        q_out: &mut impl DeviceOut<bf16>,
        gate_out: &mut impl DeviceOut<bf16>,
        start_pos_ptr: &CudaSlice<i32>,
        branch_parent_ptr: Option<&CudaSlice<i32>>,
        rows: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        eps: f32,
        rope_theta: f32,
    ) -> anyhow::Result<()> {
        self.prep_kv_mrope(
            ops,
            stream,
            q_proj_out,
            k_proj_out,
            v_proj_out,
            q_norm_w,
            k_norm_w,
            q_out,
            gate_out,
            start_pos_ptr,
            branch_parent_ptr,
            None,
            rows,
            num_q_heads,
            num_kv_heads,
            eps,
            rope_theta,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "dispatches BF16, FP8, or NVFP4 QSA KV preparation with optional 3D M-RoPE"
    )]
    pub(super) fn prep_kv_mrope(
        &mut self,
        ops: &Qwen4Ops,
        stream: &Arc<CudaStream>,
        q_proj_out: &impl DeviceIn<bf16>,
        k_proj_out: &impl DeviceIn<bf16>,
        v_proj_out: &impl DeviceIn<bf16>,
        q_norm_w: &CudaSlice<bf16>,
        k_norm_w: &CudaSlice<bf16>,
        q_out: &mut impl DeviceOut<bf16>,
        gate_out: &mut impl DeviceOut<bf16>,
        start_pos_ptr: &CudaSlice<i32>,
        branch_parent_ptr: Option<&CudaSlice<i32>>,
        mrope: Option<MropeChunk<'_>>,
        rows: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        eps: f32,
        rope_theta: f32,
    ) -> anyhow::Result<()> {
        match self {
            Self::Bf16 { k, v } => ops.qsa_prep_kv_mrope(
                stream,
                q_proj_out,
                k_proj_out,
                v_proj_out,
                q_norm_w,
                k_norm_w,
                q_out,
                gate_out,
                k,
                v,
                start_pos_ptr,
                branch_parent_ptr,
                mrope,
                rows,
                num_q_heads,
                num_kv_heads,
                eps,
                rope_theta,
            ),
            Self::Fp8Gpu { k_q, k_s, v_q, v_s } | Self::Fp8Host { k_q, k_s, v_q, v_s } => ops
                .qsa_prep_kv_fp8_mrope(
                    stream,
                    q_proj_out,
                    k_proj_out,
                    v_proj_out,
                    q_norm_w,
                    k_norm_w,
                    q_out,
                    gate_out,
                    k_q,
                    k_s,
                    v_q,
                    v_s,
                    start_pos_ptr,
                    branch_parent_ptr,
                    mrope,
                    rows,
                    num_q_heads,
                    num_kv_heads,
                    eps,
                    rope_theta,
                ),
            Self::Nvfp4Host { k_q, k_s, v_q, v_s } => ops.qsa_prep_kv_nvfp4_mrope(
                stream,
                q_proj_out,
                k_proj_out,
                v_proj_out,
                q_norm_w,
                k_norm_w,
                q_out,
                gate_out,
                k_q,
                k_s,
                v_q,
                v_s,
                start_pos_ptr,
                branch_parent_ptr,
                mrope,
                rows,
                num_q_heads,
                num_kv_heads,
                eps,
                rope_theta,
            ),
        }
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "dispatches BF16, dense/sparse FP8 GPU, and staged host-mapped QSA attention uniformly"
    )]
    pub(super) fn attention(
        &self,
        ops: &Qwen4Ops,
        stream: &Arc<CudaStream>,
        q: &impl DeviceIn<bf16>,
        gate: &impl DeviceIn<bf16>,
        selected_groups: &CudaSlice<i32>,
        host_stage: Option<&mut QsaHostStage>,
        split_scratch: Option<&mut QsaSplitScratch>,
        attn_out: &mut impl DeviceOut<bf16>,
        start_pos_ptr: &CudaSlice<i32>,
        branch_parent_ptr: Option<&CudaSlice<i32>>,
        start_pos_hint: Option<usize>,
        rows: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        group_budget: usize,
        dense_chunk: bool,
    ) -> anyhow::Result<()> {
        match self {
            Self::Bf16 { k, v } => ops.qsa_attention(
                stream,
                q,
                gate,
                k,
                v,
                selected_groups,
                attn_out,
                start_pos_ptr,
                rows,
                num_q_heads,
                num_kv_heads,
                group_budget,
            ),
            Self::Fp8Gpu { k_q, k_s, v_q, v_s } => {
                if let Some(split) = split_scratch
                    && rows <= split.max_rows()
                    && num_q_heads == num_kv_heads * 8
                {
                    ops.qsa_attention_fp8_split(
                        stream,
                        q,
                        gate,
                        k_q,
                        k_s,
                        v_q,
                        v_s,
                        selected_groups,
                        split,
                        attn_out,
                        start_pos_ptr,
                        branch_parent_ptr,
                        rows,
                        num_q_heads,
                        num_kv_heads,
                        group_budget,
                    )
                } else if dense_chunk && rows >= 128 && num_q_heads == num_kv_heads * 8 {
                    ops.qsa_attention_fp8_dense(
                        stream,
                        q,
                        gate,
                        k_q,
                        k_s,
                        v_q,
                        v_s,
                        attn_out,
                        start_pos_ptr,
                        rows,
                        num_q_heads,
                        num_kv_heads,
                    )
                } else {
                    ops.qsa_attention_fp8(
                        stream,
                        q,
                        gate,
                        k_q,
                        k_s,
                        v_q,
                        v_s,
                        selected_groups,
                        attn_out,
                        start_pos_ptr,
                        start_pos_hint,
                        rows,
                        num_q_heads,
                        num_kv_heads,
                        group_budget,
                    )
                }
            }
            Self::Fp8Host { k_q, k_s, v_q, v_s } => {
                if let Some(stage) = host_stage {
                    ops.qsa_attention_fp8_host_staged(
                        stream,
                        q,
                        gate,
                        k_q,
                        k_s,
                        v_q,
                        v_s,
                        selected_groups,
                        stage,
                        attn_out,
                        start_pos_ptr,
                        start_pos_hint,
                        rows,
                        num_q_heads,
                        num_kv_heads,
                        group_budget,
                        dense_chunk,
                    )
                } else {
                    ops.qsa_attention_fp8(
                        stream,
                        q,
                        gate,
                        k_q,
                        k_s,
                        v_q,
                        v_s,
                        selected_groups,
                        attn_out,
                        start_pos_ptr,
                        start_pos_hint,
                        rows,
                        num_q_heads,
                        num_kv_heads,
                        group_budget,
                    )
                }
            }
            Self::Nvfp4Host { k_q, k_s, v_q, v_s } => {
                let stage = host_stage
                    .context("QsaHostStage is required for NVFP4 host-mapped KV caches")?;
                ops.qsa_attention_nvfp4_host_staged(
                    stream,
                    q,
                    gate,
                    k_q,
                    k_s,
                    v_q,
                    v_s,
                    selected_groups,
                    stage,
                    attn_out,
                    start_pos_ptr,
                    start_pos_hint,
                    rows,
                    num_q_heads,
                    num_kv_heads,
                    group_budget,
                    dense_chunk,
                )
            }
        }
    }
}

/// Storage precision for Gated DeltaNet recurrent state matrices (`[num_v_heads, 128, 128]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Qwen4GdnStateMode {
    /// Full FP32 recurrent state (60 MiB/stream across 30 GDN layers).
    F32,
    /// IEEE FP16 recurrent state (30 MiB/stream; 10-bit mantissa, updated in FP32 registers).
    #[default]
    Fp16,
    /// BF16 recurrent state (30 MiB/stream; 7-bit mantissa, F32 exponent range, updated in FP32).
    Bf16,
    /// Dynamic per-v-column E4M3 FP8 recurrent state (~15.5 MiB/stream; 2x lower VRAM & DRAM traffic).
    Fp8,
}

impl Qwen4GdnStateMode {
    /// Short human-readable label for logs and benchmarks.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::Fp16 => "fp16",
            Self::Bf16 => "bf16",
            Self::Fp8 => "fp8",
        }
    }

    pub(super) const fn kernel_fmt(self) -> u8 {
        match self {
            Self::F32 => 0,
            Self::Fp16 => 1,
            Self::Bf16 => 2,
            Self::Fp8 => 3,
        }
    }
}

#[derive(Debug)]
pub(super) enum GdnRecurrentBuf {
    F32(CudaSlice<f32>),
    U16 { buf: CudaSlice<u16>, is_bf16: bool },
    Fp8(CudaSlice<u8>),
}

impl GdnRecurrentBuf {
    pub(super) fn alloc(
        stream: &Arc<CudaStream>,
        elems: usize,
        mode: Qwen4GdnStateMode,
    ) -> anyhow::Result<Self> {
        match mode {
            Qwen4GdnStateMode::F32 => Ok(Self::F32(stream.alloc_zeros::<f32>(elems)?)),
            Qwen4GdnStateMode::Fp16 => Ok(Self::U16 {
                buf: stream.alloc_zeros::<u16>(elems)?,
                is_bf16: false,
            }),
            Qwen4GdnStateMode::Bf16 => Ok(Self::U16 {
                buf: stream.alloc_zeros::<u16>(elems)?,
                is_bf16: true,
            }),
            Qwen4GdnStateMode::Fp8 => {
                // `128x128` E4M3 data + `128` FP32 per-v-column scales = `16,896` B/head.
                let bytes = elems + (elems / 128) * 4;
                Ok(Self::Fp8(stream.alloc_zeros::<u8>(bytes)?))
            }
        }
    }

    pub(super) fn memset_zeros(&mut self, stream: &Arc<CudaStream>) -> anyhow::Result<()> {
        match self {
            Self::F32(b) => stream.memset_zeros(b)?,
            Self::U16 { buf, .. } => stream.memset_zeros(buf)?,
            Self::Fp8(b) => stream.memset_zeros(b)?,
        }
        Ok(())
    }

    pub(super) fn byte_len(&self) -> usize {
        match self {
            Self::F32(b) => b.len() * std::mem::size_of::<f32>(),
            Self::U16 { buf, .. } => buf.len() * std::mem::size_of::<u16>(),
            Self::Fp8(b) => b.len(),
        }
    }

    pub(super) fn device_ptr(&self, stream: &Arc<CudaStream>) -> u64 {
        match self {
            Self::F32(b) => b.device_ptr(stream).0,
            Self::U16 { buf, .. } => buf.device_ptr(stream).0,
            Self::Fp8(b) => b.device_ptr(stream).0,
        }
    }

    pub(super) fn device_ptr_mut(&mut self, stream: &Arc<CudaStream>) -> u64 {
        match self {
            Self::F32(b) => b.device_ptr_mut(stream).0,
            Self::U16 { buf, .. } => buf.device_ptr_mut(stream).0,
            Self::Fp8(b) => b.device_ptr_mut(stream).0,
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "dispatches F32, FP16, and BF16 GDN recurrence uniformly"
    )]
    pub(super) fn recurrence(
        &mut self,
        ops: &Qwen4Ops,
        stream: &Arc<CudaStream>,
        conv_qkv: &impl DeviceIn<bf16>,
        b_in: &impl DeviceIn<bf16>,
        a_in: &impl DeviceIn<bf16>,
        a_log: &CudaSlice<f32>,
        dt_bias: &CudaSlice<f32>,
        core_out: &mut impl DeviceOut<bf16>,
        rows: usize,
        key_heads: usize,
        value_heads: usize,
    ) -> anyhow::Result<()> {
        match self {
            Self::F32(s) => ops.gdn_recurrence(
                stream,
                conv_qkv,
                b_in,
                a_in,
                a_log,
                dt_bias,
                s,
                core_out,
                rows,
                key_heads,
                value_heads,
            ),
            Self::U16 { buf, is_bf16 } => ops.gdn_recurrence_u16(
                stream,
                conv_qkv,
                b_in,
                a_in,
                a_log,
                dt_bias,
                buf,
                core_out,
                rows,
                key_heads,
                value_heads,
                *is_bf16,
            ),
            Self::Fp8(s) => ops.gdn_recurrence_fp8(
                stream,
                conv_qkv,
                b_in,
                a_in,
                a_log,
                dt_bias,
                s,
                core_out,
                rows,
                key_heads,
                value_heads,
            ),
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "dispatches F32, FP16, and BF16 Chunk-64 GDN prefill uniformly"
    )]
    pub(super) fn prefill_chunk64(
        &mut self,
        ops: &Qwen4Ops,
        stream: &Arc<CudaStream>,
        conv_qkv: &impl DeviceIn<bf16>,
        b_in: &impl DeviceIn<bf16>,
        a_in: &impl DeviceIn<bf16>,
        a_log: &CudaSlice<f32>,
        dt_bias: &CudaSlice<f32>,
        core_out: &mut impl DeviceOut<bf16>,
        scratch: &mut GdnChunkScratch,
        rows: usize,
        key_heads: usize,
        value_heads: usize,
    ) -> anyhow::Result<()> {
        match self {
            Self::F32(s) => ops.gdn_prefill_chunk64(
                stream,
                conv_qkv,
                b_in,
                a_in,
                a_log,
                dt_bias,
                s,
                core_out,
                scratch,
                rows,
                key_heads,
                value_heads,
            ),
            Self::U16 { buf, is_bf16 } => ops.gdn_prefill_chunk64_u16(
                stream,
                conv_qkv,
                b_in,
                a_in,
                a_log,
                dt_bias,
                buf,
                core_out,
                scratch,
                rows,
                key_heads,
                value_heads,
                *is_bf16,
            ),
            Self::Fp8(s) => ops.gdn_prefill_chunk64_fp8(
                stream,
                conv_qkv,
                b_in,
                a_in,
                a_log,
                dt_bias,
                s,
                core_out,
                scratch,
                rows,
                key_heads,
                value_heads,
            ),
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "dispatches F32, FP16, and BF16 verify-record GDN recurrence uniformly"
    )]
    pub(super) fn verify_record(
        &self,
        ops: &Qwen4Ops,
        stream: &Arc<CudaStream>,
        conv_qkv: &impl DeviceIn<bf16>,
        b_in: &impl DeviceIn<bf16>,
        a_in: &impl DeviceIn<bf16>,
        a_log: &CudaSlice<f32>,
        dt_bias: &CudaSlice<f32>,
        rec_k: &mut CudaSlice<f32>,
        rec_v: &mut CudaSlice<f32>,
        rec_db: &mut CudaSlice<f32>,
        core_out: &mut impl DeviceOut<bf16>,
        branch_parent_ptr: Option<&CudaSlice<i32>>,
        rows: usize,
        key_heads: usize,
        value_heads: usize,
    ) -> anyhow::Result<()> {
        match self {
            Self::F32(s) => ops.gdn_recurrence_verify_record(
                stream,
                conv_qkv,
                b_in,
                a_in,
                a_log,
                dt_bias,
                s,
                rec_k,
                rec_v,
                rec_db,
                core_out,
                branch_parent_ptr,
                rows,
                key_heads,
                value_heads,
            ),
            Self::U16 { buf, is_bf16 } => ops.gdn_recurrence_verify_record_u16(
                stream,
                conv_qkv,
                b_in,
                a_in,
                a_log,
                dt_bias,
                buf,
                rec_k,
                rec_v,
                rec_db,
                core_out,
                branch_parent_ptr,
                rows,
                key_heads,
                value_heads,
                *is_bf16,
            ),
            Self::Fp8(s) => ops.gdn_recurrence_verify_record_fp8(
                stream,
                conv_qkv,
                b_in,
                a_in,
                a_log,
                dt_bias,
                s,
                rec_k,
                rec_v,
                rec_db,
                core_out,
                branch_parent_ptr,
                rows,
                key_heads,
                value_heads,
            ),
        }
    }
}

#[derive(Debug)]
pub(super) struct GdnState {
    /// `[3, conv_dim]` BF16 causal depthwise conv1d history.
    pub(super) conv: CudaSlice<bf16>,
    /// `[num_v_heads, 128, 128]` F32, FP16, or BF16 gated delta rule recurrent state.
    pub(super) recurrent: GdnRecurrentBuf,
}

/// Storage precision for QSA compressed indexer keys (`k_comp_cache`, 1 group per 4 tokens).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Qwen4IndexerMode {
    /// Unquantized BF16 compressed indexer keys (`256 B/group` = `64 B/tok/layer` = `640 B/tok`).
    #[default]
    Bf16,
    /// Per-group FP8-E4M3 compressed indexer keys packed in 8-group (`1,056 B`) superblocks
    /// (`128` E4M3 elements + `1` F32 scale = `132 B/group` = `33 B/tok/layer` = `330 B/tok`,
    /// cutting GPU indexer VRAM ~1.94x and halving `qsa_indexer_score` DRAM traffic).
    Fp8,
}

impl Qwen4IndexerMode {
    /// Packed byte size of one 8-group FP8 indexer superblock (`8 * 128 B` E4M3 + `8 * 4 B` F32).
    pub const FP8_BLOCK_BYTES: usize = 1056;

    /// Short human-readable label for logs and benchmarks.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Fp8 => "fp8",
        }
    }

    /// Returns `true` when compressed indexer keys are stored in FP8.
    #[must_use]
    pub const fn is_fp8(self) -> bool {
        matches!(self, Self::Fp8)
    }

    /// Approximate GPU VRAM bytes per sequence position per QSA layer for compressed indexer keys.
    #[must_use]
    pub const fn bytes_per_pos_per_layer(self, cfg: &Qwen4Config) -> usize {
        match self {
            Self::Bf16 => (cfg.indexer_head_dim * 2) / cfg.indexer_compress_ratio,
            Self::Fp8 => (cfg.indexer_head_dim + 4) / cfg.indexer_compress_ratio,
        }
    }
}

#[derive(Debug)]
pub(super) enum KCompCache {
    Bf16(KvBuf<bf16>),
    /// Packed 8-group superblocks (`1,056 B` per 8 groups).
    Fp8(KvBuf<u8>),
}

impl KCompCache {
    pub(super) fn alloc(
        stream: &Arc<CudaStream>,
        max_groups: usize,
        idx_dim: usize,
        mode: Qwen4IndexerMode,
        pools: Option<&Qwen4KvPools>,
    ) -> anyhow::Result<Self> {
        match mode {
            Qwen4IndexerMode::Bf16 => {
                let elems = max_groups.max(1) * idx_dim;
                let buf = if let Some(p) = pools {
                    KvBuf::reserve_pooled(stream, &p.gpu, elems)?
                } else {
                    KvBuf::alloc_device(stream, elems)?
                };
                Ok(Self::Bf16(buf))
            }
            Qwen4IndexerMode::Fp8 => {
                ensure!(
                    idx_dim == 128,
                    "FP8 compressed indexer cache requires indexer_head_dim=128, got {idx_dim}"
                );
                let bytes = max_groups.div_ceil(8).max(1) * Qwen4IndexerMode::FP8_BLOCK_BYTES;
                let buf = if let Some(p) = pools {
                    KvBuf::reserve_pooled(stream, &p.gpu, bytes)?
                } else {
                    KvBuf::alloc_device(stream, bytes)?
                };
                Ok(Self::Fp8(buf))
            }
        }
    }

    pub(super) const fn is_fp8(&self) -> bool {
        matches!(self, Self::Fp8(_))
    }

    pub(super) fn device_ptr_u64(&self, stream: &CudaStream) -> u64 {
        match self {
            Self::Bf16(b) => b.device_ptr(stream).0,
            Self::Fp8(b) => b.device_ptr(stream).0,
        }
    }

    pub(super) fn device_ptr_mut_u64(&mut self, stream: &CudaStream) -> u64 {
        match self {
            Self::Bf16(b) => b.device_ptr_mut(stream).0,
            Self::Fp8(b) => b.device_ptr_mut(stream).0,
        }
    }

    pub(super) fn pages_to(&self, groups: usize, idx_dim: usize) -> usize {
        match self {
            Self::Bf16(b) => b.pages_to(groups.max(1) * idx_dim),
            Self::Fp8(b) => {
                b.pages_to(groups.div_ceil(8).max(1) * Qwen4IndexerMode::FP8_BLOCK_BYTES)
            }
        }
    }

    pub(super) fn ensure_mapped(
        &mut self,
        groups: usize,
        idx_dim: usize,
        stream: &CudaStream,
    ) -> anyhow::Result<()> {
        match self {
            Self::Bf16(b) => b.ensure_mapped(groups.max(1) * idx_dim, true, stream),
            Self::Fp8(b) => b.ensure_mapped(
                groups.div_ceil(8).max(1) * Qwen4IndexerMode::FP8_BLOCK_BYTES,
                true,
                stream,
            ),
        }
    }

    pub(super) fn append_region(
        &self,
        stream: &CudaStream,
        groups: usize,
        idx_dim: usize,
        out: &mut Vec<(u64, usize)>,
    ) {
        let bytes = match self {
            Self::Bf16(_) => groups * idx_dim * std::mem::size_of::<bf16>(),
            Self::Fp8(_) => groups.div_ceil(8) * Qwen4IndexerMode::FP8_BLOCK_BYTES,
        };
        if bytes > 0 {
            out.push((self.device_ptr_u64(stream), bytes));
        }
    }

    pub(super) fn mapped_pages(&self) -> usize {
        match self {
            Self::Bf16(b) => b.mapped_pages(),
            Self::Fp8(b) => b.mapped_pages(),
        }
    }

    pub(super) fn unmap_all(&mut self) -> anyhow::Result<()> {
        match self {
            Self::Bf16(b) => b.unmap_all(),
            Self::Fp8(b) => b.unmap_all(),
        }
    }
}

#[derive(Debug)]
pub(super) struct QsaState {
    /// Key/value cache storage (BF16 on GPU, FP8-g32 on GPU, or FP8/NVFP4-g32 in host RAM).
    pub(super) kv: QsaKvCache,
    /// `[4, indexer_head_dim]` BF16 incomplete compression group tail.
    pub(super) idx_tail: CudaSlice<bf16>,
    /// Compressed indexer keys (`[max_groups, indexer_head_dim]` BF16 or packed 8-group FP8).
    pub(super) k_comp_cache: KCompCache,
}

impl QsaState {
    pub(super) fn alloc(
        stream: &Arc<CudaStream>,
        capacity: usize,
        cfg: &Qwen4Config,
        kv_mode: Qwen4KvMode,
        indexer_mode: Qwen4IndexerMode,
        pools: Option<&Qwen4KvPools>,
    ) -> anyhow::Result<Self> {
        let max_groups = capacity.div_ceil(cfg.indexer_compress_ratio);
        let k_comp_cache = KCompCache::alloc(
            stream,
            max_groups,
            cfg.indexer_head_dim,
            indexer_mode,
            pools,
        )?;
        Ok(Self {
            kv: QsaKvCache::alloc(stream, capacity, cfg, kv_mode, pools)?,
            idx_tail: stream.alloc_zeros::<bf16>(4 * cfg.indexer_head_dim)?,
            k_comp_cache,
        })
    }

    pub(super) fn needed_pages(&self, positions: usize, cfg: &Qwen4Config) -> (usize, usize) {
        let groups = positions.div_ceil(cfg.indexer_compress_ratio);
        let idx_pages = self.k_comp_cache.pages_to(groups, cfg.indexer_head_dim);
        let (kv_gpu, kv_host) = self.kv.needed_pages(positions, cfg);
        (idx_pages + kv_gpu, kv_host)
    }

    pub(super) fn ensure_mapped(
        &mut self,
        positions: usize,
        cfg: &Qwen4Config,
        stream: &CudaStream,
    ) -> anyhow::Result<()> {
        let groups = positions.div_ceil(cfg.indexer_compress_ratio);
        self.k_comp_cache
            .ensure_mapped(groups, cfg.indexer_head_dim, stream)?;
        self.kv.ensure_mapped(positions, cfg, stream)
    }

    pub(super) fn append_regions(
        &self,
        stream: &CudaStream,
        positions: usize,
        cfg: &Qwen4Config,
        kv_kind: PrefixRegionKind,
        out: &mut Vec<(u64, usize, PrefixRegionKind)>,
    ) {
        out.push((
            self.idx_tail.device_ptr(stream).0,
            self.idx_tail.len() * std::mem::size_of::<bf16>(),
            PrefixRegionKind::Mutable,
        ));
        let groups = positions.div_ceil(cfg.indexer_compress_ratio);
        let mut comp_tmp = Vec::with_capacity(1);
        self.k_comp_cache
            .append_region(stream, groups, cfg.indexer_head_dim, &mut comp_tmp);
        for (ptr, bytes) in comp_tmp {
            out.push((ptr, bytes, PrefixRegionKind::Mutable));
        }
        let mut kv_tmp = Vec::with_capacity(4);
        self.kv.append_regions(stream, positions, cfg, &mut kv_tmp);
        for (ptr, bytes) in kv_tmp {
            out.push((ptr, bytes, kv_kind));
        }
    }

    pub(super) fn mapped_pages(&self) -> (usize, usize) {
        let idx_pages = self.k_comp_cache.mapped_pages();
        let (kv_gpu, kv_host) = self.kv.mapped_pages();
        (idx_pages + kv_gpu, kv_host)
    }

    pub(super) fn unmap_all(&mut self) -> anyhow::Result<()> {
        self.k_comp_cache.unmap_all()?;
        self.kv.unmap_all()
    }
}

#[derive(Debug)]
pub(super) struct PleState {
    /// `[2]` I64 previous token IDs (initialized to `[eos, eos]`).
    pub(super) token_hist: CudaSlice<i64>,
    /// `[9, hc_hidden]` BF16 dilated causal conv1d history (`(k=4 - 1) * d=3 = 9`).
    pub(super) conv: CudaSlice<bf16>,
}

#[derive(Debug)]
#[expect(
    clippy::large_enum_variant,
    reason = "only 40 layer entries exist for the lifetime of the model"
)]
pub(super) enum LayerState {
    Linear(GdnState),
    Full(QsaState),
}
