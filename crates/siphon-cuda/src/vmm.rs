//! Device memory whose virtual addresses stay fixed while its physical pages come and go.
//!
//! A [`PagePool`] creates physical pages of the allocation granularity once, with
//! `cuMemCreate`. A [`Pooled`] buffer reserves virtual addresses for its largest size with
//! `cuMemAddressReserve`, which takes no memory, and maps pages from the pool at its start
//! as it grows ([`Pooled::map_to`]), and unmaps them when it shrinks ([`Pooled::unmap_from`]).
//! Kernels and CUDA graphs keep the buffer's address, since it never moves.
//!
//! A page may be mapped into several buffers at once ([`Pooled::map_shared`]): a page is an
//! `Arc`, and it returns to the pool when its last mapping goes. Whoever unmaps a page must
//! first make sure no queued work reads or writes it.

use std::sync::{Arc, Mutex, PoisonError};

use anyhow::{Context as _, ensure};
use cudarc::driver::{CudaContext, CudaStream, sys};

/// Physical backing location for a [`PagePool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PageLocation {
    /// Device VRAM (`CU_MEM_LOCATION_TYPE_DEVICE`).
    Device,
    /// Pinned system RAM mapped into device UVA (`CU_MEM_LOCATION_TYPE_HOST`).
    Host,
}

/// What `cuMemCreate` describes: pinned device or host memory.
fn properties(device: i32, location: PageLocation) -> sys::CUmemAllocationProp {
    // SAFETY: the struct is plain old data, for which all zeros is a valid value.
    let mut prop: sys::CUmemAllocationProp = unsafe { std::mem::zeroed() };
    prop.type_ = sys::CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location = match location {
        PageLocation::Device => sys::CUmemLocation {
            type_: sys::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE,
            id: device,
        },
        PageLocation::Host => sys::CUmemLocation {
            type_: sys::CUmemLocationType::CU_MEM_LOCATION_TYPE_HOST,
            id: 0,
        },
    };
    prop
}

fn granularity_for(
    ctx: &Arc<CudaContext>,
    location: PageLocation,
) -> anyhow::Result<(usize, usize)> {
    ctx.bind_to_thread()?;
    let prop = properties(ctx.cu_device(), location);
    let get = |flag| -> anyhow::Result<usize> {
        let mut bytes = 0usize;
        // SAFETY: `prop` describes the target memory location, and `bytes` is what the call writes.
        unsafe { sys::cuMemGetAllocationGranularity(&raw mut bytes, &raw const prop, flag) }
            .result()
            .context("reading the allocation granularity")?;
        Ok(bytes)
    };
    Ok((
        get(sys::CUmemAllocationGranularity_flags::CU_MEM_ALLOC_GRANULARITY_MINIMUM)?,
        get(sys::CUmemAllocationGranularity_flags::CU_MEM_ALLOC_GRANULARITY_RECOMMENDED)?,
    ))
}

/// The device's allocation granularities in bytes: the minimum and the recommended.
///
/// # Errors
///
/// Returns an error if the context cannot be bound or CUDA cannot query either value.
pub fn granularity(ctx: &Arc<CudaContext>) -> anyhow::Result<(usize, usize)> {
    granularity_for(ctx, PageLocation::Device)
}

/// Host-pinned VMM allocation granularities in bytes: the minimum and the recommended.
///
/// # Errors
///
/// Returns an error if the context cannot be bound or the driver does not support host VMM.
pub fn host_granularity(ctx: &Arc<CudaContext>) -> anyhow::Result<(usize, usize)> {
    granularity_for(ctx, PageLocation::Host)
}

/// Returns `true` when the CUDA driver supports host-pinned VMM allocations
/// (`CU_MEM_LOCATION_TYPE_HOST`) on `ctx`.
#[must_use]
pub fn host_vmm_supported(ctx: &Arc<CudaContext>) -> bool {
    host_granularity(ctx).is_ok()
}

struct PoolState {
    free: Vec<sys::CUmemGenericAllocationHandle>,
    created: usize,
    max_pages: usize,
}

struct PoolShared {
    ctx: Arc<CudaContext>,
    location: PageLocation,
    page: usize,
    state: Mutex<PoolState>,
}

impl PoolShared {
    fn state(&self) -> std::sync::MutexGuard<'_, PoolState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl Drop for PoolShared {
    fn drop(&mut self) {
        let _ = self.ctx.bind_to_thread();
        for &handle in &self
            .state
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner)
            .free
        {
            // SAFETY: every page is back in the free list, so none is mapped.
            let _ = unsafe { sys::cuMemRelease(handle) };
        }
    }
}

/// Physical device pages of the allocation granularity, created once.
#[derive(Clone)]
pub struct PagePool(Arc<PoolShared>);

/// Reads pool occupancy without keeping its device allocations alive.
#[derive(Debug)]
pub struct PagePoolUsage(std::sync::Weak<PoolShared>);

impl PagePoolUsage {
    /// Returns the pool's free and total page counts while it is live.
    #[must_use]
    pub fn pages(&self) -> Option<(usize, usize)> {
        let pool = self.0.upgrade()?;
        let st = pool.state();
        let free = st.free.len() + st.max_pages.saturating_sub(st.created);
        Some((free, st.max_pages))
    }
}

impl std::fmt::Debug for PagePool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let st = self.0.state();
        let free = st.free.len() + st.max_pages.saturating_sub(st.created);
        f.debug_struct("PagePool")
            .field("location", &self.0.location)
            .field("page", &self.0.page)
            .field("total", &st.max_pages)
            .field("created", &st.created)
            .field("free", &free)
            .finish()
    }
}

/// One physical page, mapped wherever its `Arc`s are. It returns to its pool when the last
/// one goes.
pub struct Page {
    handle: sys::CUmemGenericAllocationHandle,
    pool: Arc<PoolShared>,
}

impl std::fmt::Debug for Page {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Page")
            .field("bytes", &self.pool.page)
            .finish_non_exhaustive()
    }
}

impl Drop for Page {
    fn drop(&mut self) {
        self.pool.state().free.push(self.handle);
    }
}

impl PagePool {
    /// Creates `pages` device pages of the device's minimum granularity eagerly.
    ///
    /// # Errors
    ///
    /// Returns an error if CUDA cannot query the granularity or allocate the pages.
    pub fn new(ctx: &Arc<CudaContext>, pages: usize) -> anyhow::Result<Self> {
        let (page, _) = granularity(ctx)?;
        Self::with_page(ctx, pages, page)
    }

    /// Creates a lazy device [`PagePool`] that allocates physical VRAM pages on demand up to
    /// `max_pages` (and caches released pages for reuse).
    ///
    /// # Errors
    ///
    /// Returns an error if CUDA cannot query the device VMM granularity.
    pub fn new_device_lazy(ctx: &Arc<CudaContext>, max_pages: usize) -> anyhow::Result<Self> {
        let (page, _) = granularity(ctx)?;
        Ok(Self(Arc::new(PoolShared {
            ctx: Arc::clone(ctx),
            location: PageLocation::Device,
            page,
            state: Mutex::new(PoolState {
                free: Vec::new(),
                created: 0,
                max_pages,
            }),
        })))
    }

    /// Creates a lazy host-pinned [`PagePool`] (`CU_MEM_LOCATION_TYPE_HOST`) that allocates
    /// pinned host RAM pages on demand up to `max_pages` and maps them into device UVA.
    ///
    /// # Errors
    ///
    /// Returns an error if the CUDA driver does not support host VMM allocations.
    pub fn new_host_lazy(ctx: &Arc<CudaContext>, max_pages: usize) -> anyhow::Result<Self> {
        let (page, _) = host_granularity(ctx)?;
        Ok(Self(Arc::new(PoolShared {
            ctx: Arc::clone(ctx),
            location: PageLocation::Host,
            page,
            state: Mutex::new(PoolState {
                free: Vec::new(),
                created: 0,
                max_pages,
            }),
        })))
    }

    /// Creates `pages` device pages of `page` bytes, a multiple of the granularity.
    ///
    /// # Errors
    ///
    /// Returns an error if the page size is zero or misaligned, or if CUDA cannot
    /// query the granularity or allocate the requested pages.
    pub fn with_page(ctx: &Arc<CudaContext>, pages: usize, page: usize) -> anyhow::Result<Self> {
        let (min, _) = granularity(ctx)?;
        ensure!(
            page > 0 && page.is_multiple_of(min),
            "a page of {page} bytes is not a multiple of the granularity, {min}"
        );
        let prop = properties(ctx.cu_device(), PageLocation::Device);
        let mut free = Vec::with_capacity(pages);
        let shared = |free: Vec<sys::CUmemGenericAllocationHandle>| {
            let created = free.len();
            Arc::new(PoolShared {
                ctx: Arc::clone(ctx),
                location: PageLocation::Device,
                page,
                state: Mutex::new(PoolState {
                    free,
                    created,
                    max_pages: pages,
                }),
            })
        };
        for created in 0..pages {
            let mut handle = 0;
            // SAFETY: `prop` describes the context's device, which is bound to the thread.
            let made =
                unsafe { sys::cuMemCreate(&raw mut handle, page, &raw const prop, 0) }.result();
            if let Err(e) = made {
                // The pages so far go back to the driver with the pool.
                drop(shared(free));
                return Err(e).with_context(|| {
                    format!(
                        "creating page {created} of {pages} ({} MiB each)",
                        page >> 20
                    )
                });
            }
            free.push(handle);
        }
        Ok(Self(shared(free)))
    }

    /// Backing memory location of pages in this pool.
    #[must_use]
    pub fn location(&self) -> PageLocation {
        self.0.location
    }

    /// Bytes in each physical page.
    #[must_use]
    pub fn page_bytes(&self) -> usize {
        self.0.page
    }

    /// Maximum number of physical pages in the pool, including uncreated lazy capacity.
    #[must_use]
    pub fn total_pages(&self) -> usize {
        self.0.state().max_pages
    }

    /// Number of physical pages already backed by `cuMemCreate` (mapped + free).
    #[must_use]
    pub fn created_pages(&self) -> usize {
        self.0.state().created
    }

    /// Number of available pages at the time of the query (cached free + uncreated lazy budget).
    #[must_use]
    pub fn free_pages(&self) -> usize {
        let st = self.0.state();
        st.free.len() + st.max_pages.saturating_sub(st.created)
    }

    /// Adjusts the maximum page budget (clamped up to already-created pages).
    pub fn set_max_pages(&self, max_pages: usize) {
        let mut st = self.0.state();
        st.max_pages = max_pages.max(st.created);
    }

    /// Eagerly allocates any remaining uncreated pages up to `total_pages()`.
    ///
    /// # Errors
    ///
    /// Returns an error if `cuMemCreate` fails (any pages created so far stay usable in the pool).
    pub fn preallocate_all(&self) -> anyhow::Result<()> {
        self.0.ctx.bind_to_thread()?;
        let prop = properties(self.0.ctx.cu_device(), self.0.location);
        let page = self.0.page;
        loop {
            {
                let st = self.0.state();
                if st.created >= st.max_pages {
                    return Ok(());
                }
            }
            let mut handle = 0;
            // SAFETY: `prop` describes a valid CUDA location and `ctx` is bound to this thread.
            unsafe { sys::cuMemCreate(&raw mut handle, page, &raw const prop, 0) }
                .result()
                .with_context(|| {
                    format!(
                        "preallocating {:?} VMM page ({} MiB)",
                        self.0.location,
                        page >> 20
                    )
                })?;
            let mut st = self.0.state();
            if st.created < st.max_pages {
                st.free.push(handle);
                st.created += 1;
            } else {
                drop(st);
                // SAFETY: handle was never mapped or placed in the pool.
                let _ = unsafe { sys::cuMemRelease(handle) };
                return Ok(());
            }
        }
    }

    /// Creates a non-owning reader of the pool's occupancy.
    #[must_use]
    pub fn usage(&self) -> PagePoolUsage {
        PagePoolUsage(Arc::downgrade(&self.0))
    }

    fn take(&self) -> anyhow::Result<Option<Arc<Page>>> {
        let need_create = {
            let mut st = self.0.state();
            if let Some(handle) = st.free.pop() {
                return Ok(Some(Arc::new(Page {
                    handle,
                    pool: Arc::clone(&self.0),
                })));
            }
            if st.created < st.max_pages {
                st.created += 1;
                true
            } else {
                false
            }
        };
        if !need_create {
            return Ok(None);
        }
        self.0.ctx.bind_to_thread()?;
        let prop = properties(self.0.ctx.cu_device(), self.0.location);
        let mut handle = 0;
        // SAFETY: `prop` describes a valid CUDA location and `ctx` is bound to this thread.
        let made =
            unsafe { sys::cuMemCreate(&raw mut handle, self.0.page, &raw const prop, 0) }.result();
        if let Err(e) = made {
            let mut st = self.0.state();
            st.created = st.created.saturating_sub(1);
            return Err(e).with_context(|| {
                format!(
                    "creating {:?} VMM page ({} MiB)",
                    self.0.location,
                    self.0.page >> 20
                )
            });
        }
        Ok(Some(Arc::new(Page {
            handle,
            pool: Arc::clone(&self.0),
        })))
    }
}

/// Device memory at a fixed virtual address, of up to its reserved size, of which the first
/// [`Pooled::mapped_bytes`] are backed by pages of its pool.
pub struct Pooled {
    base: sys::CUdeviceptr,
    reserved: usize,
    pages: Vec<Arc<Page>>,
    pool: PagePool,
}

impl std::fmt::Debug for Pooled {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Pooled")
            .field("reserved", &self.reserved)
            .field("pages", &self.pages.len())
            .finish_non_exhaustive()
    }
}

impl Pooled {
    /// Reserves virtual addresses for `bytes`, rounded up to whole pages, with none mapped.
    ///
    /// # Errors
    ///
    /// Returns an error if the rounded size overflows or CUDA cannot bind the context
    /// or reserve the address range.
    pub fn reserve(pool: &PagePool, bytes: usize) -> anyhow::Result<Self> {
        let ctx = &pool.0.ctx;
        ctx.bind_to_thread()?;
        let reserved = bytes
            .max(1)
            .checked_next_multiple_of(pool.0.page)
            .context("virtual memory reservation size overflow")?;
        let mut base = 0;
        // SAFETY: the call writes the reserved range's start to `base`.
        unsafe { sys::cuMemAddressReserve(&raw mut base, reserved, pool.0.page, 0, 0) }
            .result()
            .with_context(|| format!("reserving {} MiB of addresses", reserved >> 20))?;
        Ok(Self {
            base,
            reserved,
            pages: Vec::new(),
            pool: pool.clone(),
        })
    }

    /// The fixed device address of the reservation, valid for access only in mapped pages.
    #[must_use]
    pub fn ptr(&self) -> u64 {
        self.base
    }

    /// Size of the entire virtual reservation in bytes, rounded up to whole pages.
    #[must_use]
    pub fn reserved_bytes(&self) -> usize {
        self.reserved
    }

    /// Bytes currently backed by physical pages at the start of the reservation.
    #[must_use]
    pub fn mapped_bytes(&self) -> usize {
        self.pages.len() * self.pool.0.page
    }

    /// Bytes in each page of the associated pool.
    #[must_use]
    pub fn page_bytes(&self) -> usize {
        self.pool.0.page
    }

    /// The pool the pages come from.
    #[must_use]
    pub fn pool(&self) -> &PagePool {
        &self.pool
    }

    /// The mapped pages, from the start.
    #[must_use]
    pub fn pages(&self) -> &[Arc<Page>] {
        &self.pages
    }

    /// Pages more that [`Self::map_to`] `bytes` would take from the pool.
    #[must_use]
    pub fn pages_to(&self, bytes: usize) -> usize {
        bytes
            .min(self.reserved)
            .div_ceil(self.pool.0.page)
            .saturating_sub(self.pages.len())
    }

    /// Maps pages until at least the first `bytes` (at most the reserved size) are backed,
    /// without zeroing the newly mapped pages. Returns the number of newly mapped bytes.
    /// Fails, mapping nothing, if the pool lacks them.
    ///
    /// Initialize newly mapped bytes before reading them.
    ///
    /// # Errors
    ///
    /// Returns an error if the pool has too few pages or CUDA rejects a mapping.
    pub fn map_to_uninit(&mut self, bytes: usize) -> anyhow::Result<usize> {
        let more = self.pages_to(bytes);
        if more == 0 {
            return Ok(0);
        }
        let mut pages = Vec::with_capacity(more);
        for _ in 0..more {
            let Some(page) = self.pool.take()? else {
                anyhow::bail!(
                    "the {:?} KV pool is out of pages: {more} more needed, {} free of {}",
                    self.pool.0.location,
                    pages.len(),
                    self.pool.total_pages()
                );
            };
            pages.push(page);
        }
        self.map_pages(pages)?;
        Ok(more * self.pool.0.page)
    }

    /// Maps pages until at least the first `bytes` (at most the reserved size) are backed,
    /// and zeroes the new pages on `stream`. Fails, mapping nothing, if the pool lacks them.
    ///
    /// # Errors
    ///
    /// Returns an error if mapping fails or CUDA cannot queue the initialization.
    pub fn map_to(&mut self, bytes: usize, stream: &CudaStream) -> anyhow::Result<()> {
        let start = self.mapped_bytes();
        let added = self.map_to_uninit(bytes)?;
        if added == 0 {
            return Ok(());
        }
        // SAFETY: the range was just mapped with read and write access, and work queued
        // on `stream` after this sees the zeros.
        unsafe { sys::cuMemsetD8Async(self.base + start as u64, 0, added, stream.cu_stream()) }
            .result()
            .context("zeroing new pages")?;
        Ok(())
    }

    /// Zeroes every currently mapped byte of this reservation in one async memset on
    /// `stream`. Does nothing when no pages are mapped.
    ///
    /// # Errors
    ///
    /// Returns an error if CUDA cannot queue the initialization.
    pub fn zero_mapped(&self, stream: &CudaStream) -> anyhow::Result<()> {
        let mapped = self.mapped_bytes();
        if mapped == 0 {
            return Ok(());
        }
        // SAFETY: `[self.base, self.base + mapped)` is currently mapped with RW access.
        unsafe { sys::cuMemsetD8Async(self.base, 0, mapped, stream.cu_stream()) }
            .result()
            .context("zeroing mapped pages")?;
        Ok(())
    }

    /// Maps `pages`, which other buffers may map too, after the mapped ones, without
    /// zeroing them.
    ///
    /// The pages must have the reservation's page size. Writes to shared pages are
    /// visible to their other mappings, so order accesses across streams explicitly.
    ///
    /// # Errors
    ///
    /// Returns an error if the pages exceed the reservation or CUDA rejects a mapping.
    pub fn map_shared(&mut self, pages: &[Arc<Page>]) -> anyhow::Result<()> {
        self.map_pages(pages.to_vec())
    }

    fn map_pages(&mut self, pages: Vec<Arc<Page>>) -> anyhow::Result<()> {
        let page = self.pool.0.page;
        let start = self.mapped_bytes();
        ensure!(
            start + pages.len() * page <= self.reserved,
            "{} pages past {start} bytes overflow a reservation of {}",
            pages.len(),
            self.reserved
        );
        if pages.is_empty() {
            return Ok(());
        }
        self.pool.0.ctx.bind_to_thread()?;
        for (i, p) in pages.iter().enumerate() {
            let at = self.base + (start + i * page) as u64;
            // SAFETY: `at` is a page-aligned unmapped page of this reservation, and the
            // handle a live page of the pool's size.
            unsafe { sys::cuMemMap(at, page, 0, p.handle, 0) }
                .result()
                .context("mapping a page")?;
        }
        match self.pool.0.location {
            PageLocation::Device => {
                let access = sys::CUmemAccessDesc {
                    location: properties(self.pool.0.ctx.cu_device(), PageLocation::Device)
                        .location,
                    flags: sys::CUmemAccess_flags::CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
                };
                // SAFETY: the range was just mapped.
                unsafe {
                    sys::cuMemSetAccess(
                        self.base + start as u64,
                        pages.len() * page,
                        &raw const access,
                        1,
                    )
                }
                .result()
                .context("granting device access to new pages")?;
            }
            PageLocation::Host => {
                let access = [
                    sys::CUmemAccessDesc {
                        location: properties(self.pool.0.ctx.cu_device(), PageLocation::Device)
                            .location,
                        flags: sys::CUmemAccess_flags::CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
                    },
                    sys::CUmemAccessDesc {
                        location: properties(self.pool.0.ctx.cu_device(), PageLocation::Host)
                            .location,
                        flags: sys::CUmemAccess_flags::CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
                    },
                ];
                // SAFETY: the range was just mapped with host-backed physical pages.
                unsafe {
                    sys::cuMemSetAccess(
                        self.base + start as u64,
                        pages.len() * page,
                        access.as_ptr(),
                        access.len(),
                    )
                }
                .result()
                .context("granting device+host access to new pages")?;
            }
        }
        self.pages.extend(pages);
        Ok(())
    }

    /// Unmaps every page past the first `bytes`, rounded up to a page, in one contiguous
    /// `cuMemUnmap` call. Queued work must not touch them any more.
    ///
    /// # Errors
    ///
    /// Returns an error if CUDA cannot bind the context or unmap the range.
    pub fn unmap_from(&mut self, bytes: usize) -> anyhow::Result<()> {
        let keep = bytes.div_ceil(self.pool.0.page).min(self.pages.len());
        if keep == self.pages.len() {
            return Ok(());
        }
        self.pool.0.ctx.bind_to_thread()?;
        let page = self.pool.0.page;
        let count = self.pages.len() - keep;
        // SAFETY: `[base + keep * page, base + len * page)` is contiguously mapped, and
        // the caller promises no queued work uses it.
        unsafe { sys::cuMemUnmap(self.base + (keep * page) as u64, count * page) }
            .result()
            .context("unmapping pages")?;
        self.pages.truncate(keep);
        Ok(())
    }
}

impl Drop for Pooled {
    fn drop(&mut self) {
        let _ = self.unmap_from(0);
        let _ = self.pool.0.ctx.bind_to_thread();
        // SAFETY: nothing is mapped in the range any more.
        let _ = unsafe { sys::cuMemAddressFree(self.base, self.reserved) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_and_host_vmm_probe() -> anyhow::Result<()> {
        let gpu = crate::Gpu::new(0)?;
        let ctx = gpu.context();
        let stream = gpu.stream();
        let (min, rec) = granularity(ctx)?;
        assert!(min > 0 && rec >= min);

        let dev_pool = PagePool::new_device_lazy(ctx, 2)?;
        let mut dev_buf = Pooled::reserve(&dev_pool, 2 * min)?;
        dev_buf.map_to(min, stream)?;
        stream.synchronize()?;
        dev_buf.unmap_from(0)?;

        if host_vmm_supported(ctx) {
            let (hmin, hrec) = host_granularity(ctx)?;
            eprintln!(
                "host VMM supported: min={} KiB, rec={} KiB",
                hmin >> 10,
                hrec >> 10
            );
            let host_pool = PagePool::new_host_lazy(ctx, 2)?;
            let mut host_buf = Pooled::reserve(&host_pool, 2 * hmin)?;
            host_buf.map_to(hmin, stream)?;
            stream.synchronize()?;
            host_buf.unmap_from(0)?;
        } else {
            eprintln!("host VMM not supported on this platform/driver (fallback active)");
        }
        Ok(())
    }
}
