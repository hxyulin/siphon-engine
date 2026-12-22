//! Pinned double-buffered async HtoD streaming uploader and reader-based layer uploaders.

use super::dspark::GpuDsparkLayerWeights;
use super::f32_slice_to_bf16_bits;
use super::hybrid_moe::{GpuT16ExpertCache, HostT16LayerStore, HostT16MmapPool};
use super::weights::{
    GpuAttentionWeights, GpuCompressorWeights, GpuEngramWeights, GpuExpertWeight, GpuHcWeights,
    GpuHeadWeight, GpuIndexerWeights, GpuLayerWeights, GpuLinearWeight, GpuMoeWeights,
    htod_f32_le_bytes, htod_u16_le_bytes, upload_bf16_table,
};
use crate::absvq::{MoeMatrixFormat, quantize_bf16_slices_to_int8_host};
use crate::dsv41::weights::{
    Dsv41HcWeights, SafetensorsShardIndex, TensorLoc, fadvise_dontneed_range, read_exact_at_file,
};
use crate::dsv41::{Dsv41Config, Dsv41EngramTable};
use crate::dsv41_pack::Dsv41QuantManifest;
use crate::engram::EngramDiskStore;
use anyhow::{Context as _, Result, bail, ensure};
use cudarc::driver::{CudaEvent, CudaSlice, CudaStream, DevicePtrMut as _, PinnedHostSlice, sys};
use half::bf16;
use std::ffi::c_void;
use std::fs::File;
use std::path::Path;
use std::sync::Arc;

/// Default pinned host staging buffer size per double-buffer slot (`32 MiB` × 2 = `64 MiB`).
const PINNED_STAGE_BUF_BYTES: usize = 32 * 1024 * 1024;
/// Minimum tensor / contiguous expert-array byte size routed through [`PinnedStreamUploader`].
const PINNED_LARGE_TENSOR_THRESHOLD: usize = 1024 * 1024;
/// Default worker thread count for parallel `pread` slices (`6–8` saturates Gen4 NVMe queues).
const PINNED_DEFAULT_THREADS: usize = 8;
/// Target per-worker `pread` slice size (`2–4 MiB`) inside each `32 MiB` staging chunk.
const PINNED_MIN_SLICE_BYTES: usize = 2 * 1024 * 1024;
const PINNED_MAX_SLICE_BYTES: usize = 4 * 1024 * 1024;

#[derive(Clone)]
pub(crate) struct UploadSegment {
    pub(crate) file: Arc<File>,
    pub(crate) file_offset: u64,
    pub(crate) byte_len: usize,
}

/// Reusable double-buffered page-locked host staging uploader with multi-threaded positional
/// `pread` (`FileExt::read_exact_at`) and per-chunk `POSIX_FADV_DONTNEED` eviction.
///
/// Overlaps `6–8` worker threads filling pinned buffer `A` from disk (`2–4 MiB` slices) with
/// asynchronous `cuMemcpyHtoDAsync_v2` DMA from pinned buffer `B` directly into pre-allocated
/// GPU memory, keeping OS page cache near `0 GiB`.
pub(crate) struct PinnedStreamUploader {
    bufs: [PinnedHostSlice<u8>; 2],
    events: [CudaEvent; 2],
    in_flight: [bool; 2],
    next_slot: usize,
    buf_bytes: usize,
    num_threads: usize,
    large_threshold: usize,
}

impl Drop for PinnedStreamUploader {
    fn drop(&mut self) {
        for slot in 0..2 {
            if self.in_flight[slot] {
                let _ = self.events[slot].synchronize();
                self.in_flight[slot] = false;
            }
        }
    }
}

impl PinnedStreamUploader {
    /// Creates a default `2 × 32 MiB` double-buffered pinned uploader using `6–8` worker threads.
    pub(crate) fn new(stream: &Arc<CudaStream>) -> Result<Self> {
        let threads = std::thread::available_parallelism()
            .map_or(PINNED_DEFAULT_THREADS, |n| n.get().clamp(6, 8));
        Self::with_config(
            stream,
            PINNED_STAGE_BUF_BYTES,
            threads,
            PINNED_LARGE_TENSOR_THRESHOLD,
        )
    }

    /// Creates a pinned uploader with explicit buffer size, thread count, and size threshold.
    pub(crate) fn with_config(
        stream: &Arc<CudaStream>,
        buf_bytes: usize,
        num_threads: usize,
        large_threshold: usize,
    ) -> Result<Self> {
        ensure!(
            buf_bytes >= 4096 && buf_bytes.is_multiple_of(4),
            "pinned staging buffer size ({buf_bytes}) must be >= 4096 and 4-byte aligned"
        );
        let ctx = stream.context();
        let alloc_buf = || -> Result<PinnedHostSlice<u8>> {
            // SAFETY: immediately zero-initialized below before any slice reference is formed.
            let mut buf =
                unsafe { ctx.alloc_pinned_with_flags::<u8>(buf_bytes, 0) }.with_context(|| {
                    format!("allocating {} MiB pinned staging buffer", buf_bytes >> 20)
                })?;
            let ptr = buf.as_mut_ptr()?;
            // SAFETY: `ptr` owns `buf_bytes` writable bytes in page-locked host memory.
            unsafe {
                std::ptr::write_bytes(ptr, 0, buf_bytes);
            }
            Ok(buf)
        };
        let b0 = alloc_buf()?;
        let b1 = alloc_buf()?;
        let e0 = ctx
            .new_event(Some(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING))
            .context("creating pinned uploader event 0")?;
        let e1 = ctx
            .new_event(Some(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING))
            .context("creating pinned uploader event 1")?;
        Ok(Self {
            bufs: [b0, b1],
            events: [e0, e1],
            in_flight: [false, false],
            next_slot: 0,
            buf_bytes,
            num_threads: num_threads.max(1),
            large_threshold,
        })
    }

    /// Waits for all in-flight asynchronous HtoD transfers from both staging buffers to finish.
    pub(crate) fn flush(&mut self) -> Result<()> {
        for slot in 0..2 {
            if self.in_flight[slot] {
                self.events[slot].synchronize()?;
                self.in_flight[slot] = false;
            }
        }
        Ok(())
    }

    fn acquire_slot(&mut self) -> Result<usize> {
        let slot = self.next_slot;
        self.next_slot ^= 1;
        if self.in_flight[slot] {
            self.events[slot].synchronize()?;
            self.in_flight[slot] = false;
        }
        Ok(slot)
    }

    fn parallel_pread_into(
        num_threads: usize,
        dst: &mut [u8],
        ops: &[(Arc<File>, u64, usize)],
    ) -> Result<()> {
        type ReadTask<'a> = (&'a mut [u8], &'a Arc<File>, u64);

        let mut tasks: Vec<ReadTask<'_>> = Vec::with_capacity(ops.len());
        let mut rem = dst;
        for (file, off, len) in ops {
            let (head, tail) = rem.split_at_mut(*len);
            tasks.push((head, file, *off));
            rem = tail;
        }
        ensure!(
            rem.is_empty(),
            "parallel_pread_into op length sum mismatch ({} bytes remaining)",
            rem.len()
        );
        if tasks.len() <= 1 || num_threads <= 1 {
            for (slice, file, off) in tasks {
                read_exact_at_file(file, off, slice)
                    .with_context(|| format!("pread {} bytes at offset {off}", slice.len()))?;
                fadvise_dontneed_range(file, off, slice.len() as u64);
            }
            return Ok(());
        }

        let n_workers = num_threads.min(tasks.len());
        let mut buckets: Vec<Vec<ReadTask<'_>>> = (0..n_workers).map(|_| Vec::new()).collect();
        for (idx, task) in tasks.into_iter().enumerate() {
            buckets[idx % n_workers].push(task);
        }

        let mut first_err: Option<anyhow::Error> = None;
        std::thread::scope(|s| {
            let handles: Vec<_> = buckets
                .into_iter()
                .map(|bucket| {
                    s.spawn(move || -> Result<()> {
                        for (slice, file, off) in bucket {
                            read_exact_at_file(file, off, slice).with_context(|| {
                                format!("pread {} bytes at offset {off}", slice.len())
                            })?;
                            fadvise_dontneed_range(file, off, slice.len() as u64);
                        }
                        Ok(())
                    })
                })
                .collect();
            for h in handles {
                match h.join() {
                    Ok(Ok(())) => {}
                    Ok(Err(e)) => {
                        if first_err.is_none() {
                            first_err = Some(e);
                        }
                    }
                    Err(_) => {
                        if first_err.is_none() {
                            first_err = Some(anyhow::anyhow!("pread worker thread panicked"));
                        }
                    }
                }
            }
        });
        if let Some(err) = first_err {
            return Err(err);
        }
        Ok(())
    }

    fn upload_segments_raw(
        &mut self,
        stream: &Arc<CudaStream>,
        dev_ptr: u64,
        total_bytes: usize,
        segments: &[UploadSegment],
    ) -> Result<()> {
        let seg_sum: usize = segments.iter().map(|s| s.byte_len).sum();
        ensure!(
            seg_sum == total_bytes,
            "PinnedStreamUploader segment sum ({seg_sum}) != total_bytes ({total_bytes})"
        );
        if total_bytes == 0 {
            return Ok(());
        }

        let mut seg_idx = 0usize;
        let mut seg_off = 0usize;
        let mut dst_off = 0usize;
        let mut ops: Vec<(Arc<File>, u64, usize)> = Vec::new();

        while dst_off < total_bytes {
            let chunk_len = (total_bytes - dst_off).min(self.buf_bytes);
            let slice_cap = if chunk_len >= PINNED_MIN_SLICE_BYTES * 2 {
                (chunk_len / self.num_threads).clamp(PINNED_MIN_SLICE_BYTES, PINNED_MAX_SLICE_BYTES)
            } else {
                let min_slice = if self.buf_bytes >= 256 * 1024 {
                    64 * 1024
                } else {
                    4096
                };
                chunk_len.div_ceil(self.num_threads).max(min_slice)
            };

            ops.clear();
            let mut filled = 0usize;
            while filled < chunk_len {
                let seg = &segments[seg_idx];
                let avail = seg.byte_len - seg_off;
                let mut take = avail.min(chunk_len - filled);
                let mut cur_file_off = seg.file_offset + seg_off as u64;
                seg_off += take;
                filled += take;
                while take > 0 {
                    let piece = take.min(slice_cap);
                    ops.push((Arc::clone(&seg.file), cur_file_off, piece));
                    cur_file_off += piece as u64;
                    take -= piece;
                }
                if seg_off == seg.byte_len {
                    seg_idx += 1;
                    seg_off = 0;
                }
            }

            let slot = self.acquire_slot()?;
            {
                let buf_slice = &mut self.bufs[slot].as_mut_slice()?[..chunk_len];
                Self::parallel_pread_into(self.num_threads, buf_slice, &ops)?;
            }
            let host_ptr = self.bufs[slot].as_mut_ptr()?.cast_const();
            // SAFETY: `host_ptr` points to `chunk_len <= self.buf_bytes` initialized bytes of
            // page-locked host memory that will not be overwritten until `self.events[slot]`
            // completes; `dev_ptr + dst_off` lies within the live device allocation of
            // `total_bytes` bytes.
            unsafe {
                sys::cuMemcpyHtoDAsync_v2(
                    dev_ptr + dst_off as u64,
                    host_ptr.cast::<c_void>(),
                    chunk_len,
                    stream.cu_stream(),
                )
            }
            .result()
            .context("cuMemcpyHtoDAsync_v2 in PinnedStreamUploader")?;
            self.events[slot].record(stream)?;
            self.in_flight[slot] = true;
            dst_off += chunk_len;
        }
        Ok(())
    }

    /// Uploads a contiguous sequence of file segments into a newly allocated `CudaSlice<u8>`.
    pub(crate) fn upload_segments_u8(
        &mut self,
        stream: &Arc<CudaStream>,
        segments: &[UploadSegment],
        total_bytes: usize,
    ) -> Result<CudaSlice<u8>> {
        if total_bytes == 0 {
            return Ok(stream.alloc_zeros::<u8>(0)?);
        }
        if total_bytes < self.large_threshold {
            let mut host = vec![0u8; total_bytes];
            let mut off = 0usize;
            for seg in segments {
                read_exact_at_file(
                    &seg.file,
                    seg.file_offset,
                    &mut host[off..off + seg.byte_len],
                )?;
                fadvise_dontneed_range(&seg.file, seg.file_offset, seg.byte_len as u64);
                off += seg.byte_len;
            }
            ensure!(off == total_bytes);
            return Ok(stream.clone_htod(&host)?);
        }
        // SAFETY: `upload_segments_raw` overwrites all `total_bytes` bytes before return.
        let mut dst: CudaSlice<u8> = unsafe { stream.alloc(total_bytes)? };
        {
            let (dev_ptr, _guard) = dst.device_ptr_mut(stream);
            self.upload_segments_raw(stream, dev_ptr, total_bytes, segments)?;
        }
        Ok(dst)
    }

    fn upload_file_range_u8(
        &mut self,
        stream: &Arc<CudaStream>,
        reader: &mut SafetensorsShardIndex,
        shard_path: &Path,
        abs_offset: u64,
        byte_len: usize,
    ) -> Result<CudaSlice<u8>> {
        let file = reader.shard_file(shard_path)?;
        self.upload_segments_u8(
            stream,
            &[UploadSegment {
                file,
                file_offset: abs_offset,
                byte_len,
            }],
            byte_len,
        )
    }

    fn upload_file_range_u16_le(
        &mut self,
        stream: &Arc<CudaStream>,
        reader: &mut SafetensorsShardIndex,
        shard_path: &Path,
        abs_offset: u64,
        byte_len: usize,
    ) -> Result<CudaSlice<u16>> {
        ensure!(
            byte_len.is_multiple_of(2),
            "expected even byte length for u16 tensor, got {byte_len}"
        );
        if byte_len == 0 {
            return Ok(stream.alloc_zeros::<u16>(0)?);
        }
        let file = reader.shard_file(shard_path)?;
        #[cfg(target_endian = "little")]
        if byte_len >= self.large_threshold {
            // SAFETY: `upload_segments_raw` overwrites all `byte_len` bytes before return.
            let mut dst: CudaSlice<u16> = unsafe { stream.alloc(byte_len / 2)? };
            {
                let (dev_ptr, _guard) = dst.device_ptr_mut(stream);
                self.upload_segments_raw(
                    stream,
                    dev_ptr,
                    byte_len,
                    &[UploadSegment {
                        file,
                        file_offset: abs_offset,
                        byte_len,
                    }],
                )?;
            }
            return Ok(dst);
        }
        let mut host = vec![0u8; byte_len];
        read_exact_at_file(&file, abs_offset, &mut host)?;
        fadvise_dontneed_range(&file, abs_offset, byte_len as u64);
        htod_u16_le_bytes(stream, &host)
    }

    fn upload_file_range_f32_le(
        &mut self,
        stream: &Arc<CudaStream>,
        reader: &mut SafetensorsShardIndex,
        shard_path: &Path,
        abs_offset: u64,
        byte_len: usize,
    ) -> Result<CudaSlice<f32>> {
        ensure!(
            byte_len.is_multiple_of(4),
            "expected multiple-of-4 byte length for f32 tensor, got {byte_len}"
        );
        if byte_len == 0 {
            return Ok(stream.alloc_zeros::<f32>(0)?);
        }
        let file = reader.shard_file(shard_path)?;
        #[cfg(target_endian = "little")]
        if byte_len >= self.large_threshold {
            // SAFETY: `upload_segments_raw` overwrites all `byte_len` bytes before return.
            let mut dst: CudaSlice<f32> = unsafe { stream.alloc(byte_len / 4)? };
            {
                let (dev_ptr, _guard) = dst.device_ptr_mut(stream);
                self.upload_segments_raw(
                    stream,
                    dev_ptr,
                    byte_len,
                    &[UploadSegment {
                        file,
                        file_offset: abs_offset,
                        byte_len,
                    }],
                )?;
            }
            return Ok(dst);
        }
        let mut host = vec![0u8; byte_len];
        read_exact_at_file(&file, abs_offset, &mut host)?;
        fadvise_dontneed_range(&file, abs_offset, byte_len as u64);
        htod_f32_le_bytes(stream, &host)
    }

    fn upload_tensor_u8(
        &mut self,
        stream: &Arc<CudaStream>,
        reader: &mut SafetensorsShardIndex,
        name: &str,
    ) -> Result<CudaSlice<u8>> {
        let loc = reader.tensor_loc(name)?;
        self.upload_file_range_u8(
            stream,
            reader,
            &loc.shard_path,
            loc.abs_offset,
            loc.byte_len,
        )
    }

    fn upload_tensor_u16_le(
        &mut self,
        stream: &Arc<CudaStream>,
        reader: &mut SafetensorsShardIndex,
        name: &str,
    ) -> Result<CudaSlice<u16>> {
        let loc = reader.tensor_loc(name)?;
        self.upload_file_range_u16_le(
            stream,
            reader,
            &loc.shard_path,
            loc.abs_offset,
            loc.byte_len,
        )
    }

    fn upload_tensor_f32_le(
        &mut self,
        stream: &Arc<CudaStream>,
        reader: &mut SafetensorsShardIndex,
        name: &str,
    ) -> Result<CudaSlice<f32>> {
        let loc = reader.tensor_loc(name)?;
        self.upload_file_range_f32_le(
            stream,
            reader,
            &loc.shard_path,
            loc.abs_offset,
            loc.byte_len,
        )
    }

    /// Streams a large 2D BF16 `lm_head` weight from disk in parallel row chunks, quantizes each
    /// row chunk to symmetric per-row INT8 in parallel directly into the pinned double buffer, and
    /// uploads via `cuMemcpyHtoDAsync_v2` (bit-exact with `quantize_bf16_slices_to_int8_host`).
    #[expect(
        clippy::too_many_lines,
        reason = "parallel row-chunk BF16->INT8 quantization and double-buffered pinned HtoD upload"
    )]
    fn upload_bf16_head_as_int8(
        &mut self,
        stream: &Arc<CudaStream>,
        reader: &mut SafetensorsShardIndex,
        loc: &TensorLoc,
    ) -> Result<(CudaSlice<u8>, CudaSlice<f32>)> {
        let out_dim = loc.shape[0];
        let in_dim = loc.shape[1];
        let row_bf16_bytes = in_dim * 2;
        ensure!(
            loc.byte_len == out_dim * row_bf16_bytes,
            "BF16 head byte_len ({}) != shape {:?} * 2",
            loc.byte_len,
            loc.shape
        );
        let file = reader.shard_file(&loc.shard_path)?;
        if loc.byte_len < self.large_threshold {
            let mut bf16_bytes = vec![0u8; loc.byte_len];
            read_exact_at_file(&file, loc.abs_offset, &mut bf16_bytes)?;
            fadvise_dontneed_range(&file, loc.abs_offset, loc.byte_len as u64);
            let (q_u8, s_f32) =
                quantize_bf16_slices_to_int8_host(&[(&bf16_bytes, out_dim)], in_dim);
            return Ok((stream.clone_htod(&q_u8)?, stream.clone_htod(&s_f32)?));
        }

        let rows_per_chunk = (self.buf_bytes / row_bf16_bytes).clamp(1, out_dim);
        let mut bf16_chunk = vec![0u8; rows_per_chunk * row_bf16_bytes];
        let mut scales_host = vec![0.0f32; out_dim];
        // SAFETY: every row `0..out_dim` is written below before return.
        let mut weight: CudaSlice<u8> = unsafe { stream.alloc(out_dim * in_dim)? };
        {
            let (dev_ptr, _guard) = weight.device_ptr_mut(stream);
            let mut row_start = 0usize;
            while row_start < out_dim {
                let n_rows = (out_dim - row_start).min(rows_per_chunk);
                let chunk_bf16_len = n_rows * row_bf16_bytes;
                let file_base = loc.abs_offset + (row_start * row_bf16_bytes) as u64;

                let n_workers = self.num_threads.min(n_rows.max(1));
                let rows_per_w = n_rows.div_ceil(n_workers);
                let mut ops = Vec::with_capacity(n_workers);
                let mut r_cur = 0usize;
                while r_cur < n_rows {
                    let rc = (n_rows - r_cur).min(rows_per_w);
                    ops.push((
                        Arc::clone(&file),
                        file_base + (r_cur * row_bf16_bytes) as u64,
                        rc * row_bf16_bytes,
                    ));
                    r_cur += rc;
                }
                Self::parallel_pread_into(
                    self.num_threads,
                    &mut bf16_chunk[..chunk_bf16_len],
                    &ops,
                )?;

                let slot = self.acquire_slot()?;
                let q_bytes = n_rows * in_dim;
                {
                    let q_dst = &mut self.bufs[slot].as_mut_slice()?[..q_bytes];
                    let s_dst = &mut scales_host[row_start..row_start + n_rows];
                    let bf16_src = &bf16_chunk[..chunk_bf16_len];
                    if n_workers <= 1 {
                        let (q_u8, s_f32) =
                            quantize_bf16_slices_to_int8_host(&[(bf16_src, n_rows)], in_dim);
                        q_dst.copy_from_slice(&q_u8);
                        s_dst.copy_from_slice(&s_f32);
                    } else {
                        std::thread::scope(|s| {
                            let mut q_rem = q_dst;
                            let mut s_rem = s_dst;
                            let mut r_off = 0usize;
                            while r_off < n_rows {
                                let rc = (n_rows - r_off).min(rows_per_w);
                                let (qh, qt) = q_rem.split_at_mut(rc * in_dim);
                                let (sh, st) = s_rem.split_at_mut(rc);
                                let src_part = &bf16_src
                                    [r_off * row_bf16_bytes..(r_off + rc) * row_bf16_bytes];
                                s.spawn(move || {
                                    let (q_u8, s_f32) = quantize_bf16_slices_to_int8_host(
                                        &[(src_part, rc)],
                                        in_dim,
                                    );
                                    qh.copy_from_slice(&q_u8);
                                    sh.copy_from_slice(&s_f32);
                                });
                                q_rem = qt;
                                s_rem = st;
                                r_off += rc;
                            }
                        });
                    }
                }
                let host_ptr = self.bufs[slot].as_mut_ptr()?.cast_const();
                // SAFETY: `host_ptr` holds `q_bytes <= self.buf_bytes` initialized bytes and is
                // guarded by `self.events[slot]`; `dev_ptr + row_start * in_dim` lies in `weight`.
                unsafe {
                    sys::cuMemcpyHtoDAsync_v2(
                        dev_ptr + (row_start * in_dim) as u64,
                        host_ptr.cast::<c_void>(),
                        q_bytes,
                        stream.cu_stream(),
                    )
                }
                .result()
                .context("cuMemcpyHtoDAsync_v2 INT8 lm_head chunk")?;
                self.events[slot].record(stream)?;
                self.in_flight[slot] = true;
                row_start += n_rows;
            }
        }
        let scale = stream.clone_htod(&scales_host)?;
        Ok((weight, scale))
    }
}

pub(super) fn upload_linear_from_reader(
    stream: &Arc<CudaStream>,
    uploader: &mut PinnedStreamUploader,
    reader: &mut SafetensorsShardIndex,
    prefix: &str,
) -> Result<GpuLinearWeight> {
    let w_name = format!("{prefix}.weight");
    let s_name = format!("{prefix}.scale");
    let nv_scale_name = format!("{prefix}.weight_scale");
    let nv_gs2_name = format!("{prefix}.weight_scale_2");
    let has_scale = reader.contains(&s_name);
    let has_nvfp4 = reader.contains(&nv_scale_name) && reader.contains(&nv_gs2_name);
    let w_loc = reader.tensor_loc(&w_name)?;
    ensure!(
        w_loc.shape.len() == 2,
        "expected 2D linear `{w_name}`, got {:?}",
        w_loc.shape
    );
    let out_dim = w_loc.shape[0];
    let in_dim = w_loc.shape[1];
    match w_loc.dtype.as_str() {
        "U8" if has_nvfp4 => {
            let weight = uploader.upload_file_range_u8(
                stream,
                reader,
                &w_loc.shard_path,
                w_loc.abs_offset,
                w_loc.byte_len,
            )?;
            let scale = uploader.upload_tensor_u8(stream, reader, &nv_scale_name)?;
            let (_, gs2_bytes) = reader.read_bytes(&nv_gs2_name)?;
            ensure!(
                gs2_bytes.len() == 4,
                "expected 4-byte f32 `{nv_gs2_name}`, got {} bytes",
                gs2_bytes.len()
            );
            let gs2 = f32::from_le_bytes(gs2_bytes[..4].try_into().expect("4 bytes"));
            Ok(GpuLinearWeight::Nvfp4 {
                weight,
                scale,
                gs2,
                out_dim,
                in_dim: in_dim * 2,
            })
        }
        "F8_E4M3" | "U8" if has_scale => {
            let weight = uploader.upload_file_range_u8(
                stream,
                reader,
                &w_loc.shard_path,
                w_loc.abs_offset,
                w_loc.byte_len,
            )?;
            let scale = uploader.upload_tensor_u8(stream, reader, &s_name)?;
            Ok(GpuLinearWeight::Fp8B32Ue8m0 {
                weight,
                scale,
                out_dim,
                in_dim,
                s_stride: in_dim.div_ceil(32),
            })
        }
        "BF16" => Ok(GpuLinearWeight::Bf16 {
            data: uploader.upload_file_range_u16_le(
                stream,
                reader,
                &w_loc.shard_path,
                w_loc.abs_offset,
                w_loc.byte_len,
            )?,
            out_dim,
            in_dim,
        }),
        "F32" => {
            let (_, w_bytes) = reader.read_bytes(&w_name)?;
            let bf16_vals: Vec<u16> = w_bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| bf16::from_f32(f32::from_le_bytes(*c)).to_bits())
                .collect();
            Ok(GpuLinearWeight::Bf16 {
                data: stream.clone_htod(&bf16_vals)?,
                out_dim,
                in_dim,
            })
        }
        other => bail!("unsupported linear dtype `{other}` for `{w_name}`"),
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "handles zero-copy row-sliced HtoD upload across NVFP4, BF16, F32, and FP8-B32 linear formats"
)]
fn upload_linear_row_slice_from_reader(
    stream: &Arc<CudaStream>,
    uploader: &mut PinnedStreamUploader,
    reader: &mut SafetensorsShardIndex,
    prefix: &str,
    row_start: usize,
    row_len: usize,
) -> Result<GpuLinearWeight> {
    let w_name = format!("{prefix}.weight");
    let s_name = format!("{prefix}.scale");
    let nv_scale_name = format!("{prefix}.weight_scale");
    let nv_gs2_name = format!("{prefix}.weight_scale_2");
    let has_scale = reader.contains(&s_name);
    let has_nvfp4 = reader.contains(&nv_scale_name) && reader.contains(&nv_gs2_name);
    let w_loc = reader.tensor_loc(&w_name)?;
    ensure!(w_loc.shape.len() == 2);
    let out_dim = w_loc.shape[0];
    let in_dim = w_loc.shape[1];
    ensure!(row_start + row_len <= out_dim);
    match w_loc.dtype.as_str() {
        "U8" if has_nvfp4 => {
            let full_in_dim = in_dim * 2;
            let s_stride = full_in_dim / 16;
            let weight = uploader.upload_file_range_u8(
                stream,
                reader,
                &w_loc.shard_path,
                w_loc.abs_offset + (row_start * in_dim) as u64,
                row_len * in_dim,
            )?;
            let s_loc = reader.tensor_loc(&nv_scale_name)?;
            let scale = uploader.upload_file_range_u8(
                stream,
                reader,
                &s_loc.shard_path,
                s_loc.abs_offset + (row_start * s_stride) as u64,
                row_len * s_stride,
            )?;
            let (_, gs2_bytes) = reader.read_bytes(&nv_gs2_name)?;
            ensure!(
                gs2_bytes.len() == 4,
                "expected 4-byte f32 `{nv_gs2_name}`, got {} bytes",
                gs2_bytes.len()
            );
            let gs2 = f32::from_le_bytes(gs2_bytes[..4].try_into().expect("4 bytes"));
            Ok(GpuLinearWeight::Nvfp4 {
                weight,
                scale,
                gs2,
                out_dim: row_len,
                in_dim: full_in_dim,
            })
        }
        "BF16" => {
            let byte_off = (row_start * in_dim * 2) as u64;
            let byte_len = row_len * in_dim * 2;
            Ok(GpuLinearWeight::Bf16 {
                data: uploader.upload_file_range_u16_le(
                    stream,
                    reader,
                    &w_loc.shard_path,
                    w_loc.abs_offset + byte_off,
                    byte_len,
                )?,
                out_dim: row_len,
                in_dim,
            })
        }
        "F32" => {
            let (_, w_bytes) = reader.read_bytes(&w_name)?;
            let slice = &w_bytes[row_start * in_dim * 4..(row_start + row_len) * in_dim * 4];
            let bf16_vals: Vec<u16> = slice
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| bf16::from_f32(f32::from_le_bytes(*c)).to_bits())
                .collect();
            Ok(GpuLinearWeight::Bf16 {
                data: stream.clone_htod(&bf16_vals)?,
                out_dim: row_len,
                in_dim,
            })
        }
        "F8_E4M3" | "U8" if has_scale && row_start.is_multiple_of(32) => {
            let s_stride = in_dim.div_ceil(32);
            let weight = uploader.upload_file_range_u8(
                stream,
                reader,
                &w_loc.shard_path,
                w_loc.abs_offset + (row_start * in_dim) as u64,
                row_len * in_dim,
            )?;
            let s_loc = reader.tensor_loc(&s_name)?;
            let sb0 = row_start / 32;
            let sb_len = row_len.div_ceil(32);
            let scale = uploader.upload_file_range_u8(
                stream,
                reader,
                &s_loc.shard_path,
                s_loc.abs_offset + (sb0 * s_stride) as u64,
                sb_len * s_stride,
            )?;
            Ok(GpuLinearWeight::Fp8B32Ue8m0 {
                weight,
                scale,
                out_dim: row_len,
                in_dim,
                s_stride,
            })
        }
        _ => {
            let host = reader.load_linear(prefix)?;
            GpuLinearWeight::upload_row_slice(stream, &host, row_start, row_len)
        }
    }
}

pub(super) fn upload_wo_a_groups_from_reader(
    stream: &Arc<CudaStream>,
    uploader: &mut PinnedStreamUploader,
    reader: &mut SafetensorsShardIndex,
    prefix: &str,
    o_groups: usize,
    o_lora_rank: usize,
) -> Result<Vec<GpuLinearWeight>> {
    let mut out = Vec::with_capacity(o_groups);
    for g in 0..o_groups {
        out.push(upload_linear_row_slice_from_reader(
            stream,
            uploader,
            reader,
            prefix,
            g * o_lora_rank,
            o_lora_rank,
        )?);
    }
    Ok(out)
}

pub(super) fn upload_bf16_table_from_reader(
    stream: &Arc<CudaStream>,
    uploader: &mut PinnedStreamUploader,
    reader: &mut SafetensorsShardIndex,
    prefix: &str,
) -> Result<CudaSlice<u16>> {
    let w_name = format!("{prefix}.weight");
    let w_loc = reader.tensor_loc(&w_name)?;
    if w_loc.dtype == "BF16" {
        return uploader.upload_file_range_u16_le(
            stream,
            reader,
            &w_loc.shard_path,
            w_loc.abs_offset,
            w_loc.byte_len,
        );
    }
    let host = reader.load_linear(prefix)?;
    upload_bf16_table(stream, &host)
}

pub(super) fn upload_head_from_reader(
    stream: &Arc<CudaStream>,
    uploader: &mut PinnedStreamUploader,
    reader: &mut SafetensorsShardIndex,
    prefix: &str,
    int8_lm_head: bool,
) -> Result<GpuHeadWeight> {
    if !int8_lm_head {
        return Ok(GpuHeadWeight::Linear(upload_linear_from_reader(
            stream, uploader, reader, prefix,
        )?));
    }
    let w_name = format!("{prefix}.weight");
    let w_loc = reader.tensor_loc(&w_name)?;
    if w_loc.dtype == "BF16" && w_loc.shape.len() == 2 {
        let out_dim = w_loc.shape[0];
        let in_dim = w_loc.shape[1];
        let (weight, scale) = uploader.upload_bf16_head_as_int8(stream, reader, &w_loc)?;
        return Ok(GpuHeadWeight::Int8Rowwise {
            weight,
            scale,
            out_dim,
            in_dim,
        });
    }
    let host = reader.load_linear(prefix)?;
    GpuHeadWeight::upload(stream, &host, true)
}

fn upload_hc_from_reader(
    stream: &Arc<CudaStream>,
    reader: &mut SafetensorsShardIndex,
    prefix: &str,
    hc: usize,
    d: usize,
) -> Result<GpuHcWeights> {
    let fn_w = reader.load_f32_vec(&format!("{prefix}_fn"))?;
    let base = reader.load_f32_vec(&format!("{prefix}_base"))?;
    let sc = reader.load_f32_vec(&format!("{prefix}_scale"))?;
    ensure!(sc.len() == 3, "`{prefix}_scale` len {} != 3", sc.len());
    let hc_w = Dsv41HcWeights {
        fn_w,
        base,
        scale: [sc[0], sc[1], sc[2]],
    };
    GpuHcWeights::upload(stream, &hc_w, hc, d)
}

#[expect(
    clippy::too_many_lines,
    reason = "exhaustive upload match over all 14 AbsVQ/QTIP/T16 + NVFP4 packed expert formats"
)]
fn upload_packed_expert_from_reader(
    stream: &Arc<CudaStream>,
    uploader: &mut PinnedStreamUploader,
    reader: &mut SafetensorsShardIndex,
    prefix: &str,
    proj: &str,
    fmt: MoeMatrixFormat,
    group_shift: u32,
) -> Result<GpuExpertWeight> {
    let base = format!("{prefix}.experts.{proj}");
    match fmt {
        MoeMatrixFormat::AbsVq4d256 => {
            let codes = uploader.upload_tensor_u8(stream, reader, &format!("{base}.weight"))?;
            let scales = uploader.upload_tensor_u16_le(stream, reader, &format!("{base}.scale"))?;
            Ok(GpuExpertWeight::AbsVq4d256 {
                codes,
                scales,
                group_shift,
            })
        }
        MoeMatrixFormat::AbsVq4096 => {
            let codes = uploader.upload_tensor_u8(stream, reader, &format!("{base}.weight"))?;
            let scales = uploader.upload_tensor_u16_le(stream, reader, &format!("{base}.scale"))?;
            Ok(GpuExpertWeight::AbsVq4096 {
                codes,
                scales,
                group_shift,
            })
        }
        MoeMatrixFormat::AbsVq8d256 => {
            let codes = uploader.upload_tensor_u8(stream, reader, &format!("{base}.weight"))?;
            let scales = uploader.upload_tensor_u16_le(stream, reader, &format!("{base}.scale"))?;
            Ok(GpuExpertWeight::AbsVq8d256 {
                codes,
                scales,
                group_shift,
            })
        }
        MoeMatrixFormat::AbsVq8d16 => {
            let codes = uploader.upload_tensor_u8(stream, reader, &format!("{base}.weight"))?;
            let scales = uploader.upload_tensor_u16_le(stream, reader, &format!("{base}.scale"))?;
            Ok(GpuExpertWeight::AbsVq8d16 {
                codes,
                scales,
                group_shift,
            })
        }
        MoeMatrixFormat::QtipV2K3 => {
            let codes = uploader.upload_tensor_u8(stream, reader, &format!("{base}.weight"))?;
            let scales = uploader.upload_tensor_u16_le(stream, reader, &format!("{base}.scale"))?;
            Ok(GpuExpertWeight::QtipV2K3 {
                codes,
                scales,
                group_shift,
            })
        }
        MoeMatrixFormat::QtipV2K4 => {
            let codes = uploader.upload_tensor_u8(stream, reader, &format!("{base}.weight"))?;
            let scales = uploader.upload_tensor_u16_le(stream, reader, &format!("{base}.scale"))?;
            Ok(GpuExpertWeight::QtipV2K4 {
                codes,
                scales,
                group_shift,
            })
        }
        MoeMatrixFormat::QtipV2K5 => {
            let codes = uploader.upload_tensor_u8(stream, reader, &format!("{base}.weight"))?;
            let scales = uploader.upload_tensor_u16_le(stream, reader, &format!("{base}.scale"))?;
            Ok(GpuExpertWeight::QtipV2K5 {
                codes,
                scales,
                group_shift,
            })
        }
        MoeMatrixFormat::QtipV2K6 => {
            let codes = uploader.upload_tensor_u8(stream, reader, &format!("{base}.weight"))?;
            let scales = uploader.upload_tensor_u16_le(stream, reader, &format!("{base}.scale"))?;
            Ok(GpuExpertWeight::QtipV2K6 {
                codes,
                scales,
                group_shift,
            })
        }
        MoeMatrixFormat::QtipV2K7 => {
            let codes = uploader.upload_tensor_u8(stream, reader, &format!("{base}.weight"))?;
            let scales = uploader.upload_tensor_u16_le(stream, reader, &format!("{base}.scale"))?;
            Ok(GpuExpertWeight::QtipV2K7 {
                codes,
                scales,
                group_shift,
            })
        }
        MoeMatrixFormat::T16K2 => {
            let codes = uploader.upload_tensor_u8(stream, reader, &format!("{base}.weight"))?;
            let scales = uploader.upload_tensor_u16_le(stream, reader, &format!("{base}.scale"))?;
            Ok(GpuExpertWeight::T16K2 {
                codes,
                scales,
                group_shift,
            })
        }
        MoeMatrixFormat::T16K3 => {
            let codes = uploader.upload_tensor_u8(stream, reader, &format!("{base}.weight"))?;
            let scales = uploader.upload_tensor_u16_le(stream, reader, &format!("{base}.scale"))?;
            Ok(GpuExpertWeight::T16K3 {
                codes,
                scales,
                group_shift,
            })
        }
        MoeMatrixFormat::T16K4 => {
            let codes = uploader.upload_tensor_u8(stream, reader, &format!("{base}.weight"))?;
            let scales = uploader.upload_tensor_u16_le(stream, reader, &format!("{base}.scale"))?;
            Ok(GpuExpertWeight::T16K4 {
                codes,
                scales,
                group_shift,
            })
        }
        MoeMatrixFormat::T16K5 => {
            let codes = uploader.upload_tensor_u8(stream, reader, &format!("{base}.weight"))?;
            let scales = uploader.upload_tensor_u16_le(stream, reader, &format!("{base}.scale"))?;
            Ok(GpuExpertWeight::T16K5 {
                codes,
                scales,
                group_shift,
            })
        }
        MoeMatrixFormat::T16K6 => {
            let codes = uploader.upload_tensor_u8(stream, reader, &format!("{base}.weight"))?;
            let scales = uploader.upload_tensor_u16_le(stream, reader, &format!("{base}.scale"))?;
            Ok(GpuExpertWeight::T16K6 {
                codes,
                scales,
                group_shift,
            })
        }
        MoeMatrixFormat::T16K7 => {
            let codes = uploader.upload_tensor_u8(stream, reader, &format!("{base}.weight"))?;
            let scales = uploader.upload_tensor_u16_le(stream, reader, &format!("{base}.scale"))?;
            Ok(GpuExpertWeight::T16K7 {
                codes,
                scales,
                group_shift,
            })
        }
        MoeMatrixFormat::T16K8 => {
            let codes = uploader.upload_tensor_u8(stream, reader, &format!("{base}.weight"))?;
            let scales = uploader.upload_tensor_u16_le(stream, reader, &format!("{base}.scale"))?;
            Ok(GpuExpertWeight::T16K8 {
                codes,
                scales,
                group_shift,
            })
        }
        MoeMatrixFormat::Nvfp4 => {
            let weight = uploader.upload_tensor_u8(stream, reader, &format!("{base}.weight"))?;
            let scale =
                uploader.upload_tensor_u8(stream, reader, &format!("{base}.weight_scale"))?;
            let gs2 =
                uploader.upload_tensor_f32_le(stream, reader, &format!("{base}.weight_scale_2"))?;
            Ok(GpuExpertWeight::Nvfp4Pe { weight, scale, gs2 })
        }
        other @ MoeMatrixFormat::Mxfp4 => {
            bail!("unsupported packed DeepSeek-V4.1 expert format {other:?}")
        }
    }
}

fn upload_raw_nvfp4_experts_from_reader(
    stream: &Arc<CudaStream>,
    uploader: &mut PinnedStreamUploader,
    reader: &mut SafetensorsShardIndex,
    prefix: &str,
    proj: &str,
    num_experts: usize,
) -> Result<GpuExpertWeight> {
    let first_w = format!("{prefix}.experts.0.{proj}.weight");
    let w0 = reader.tensor_loc(&first_w)?;
    ensure!(w0.shape.len() == 2);
    let out_dim = w0.shape[0];
    let packed_k = w0.shape[1];
    let q_stride = out_dim * packed_k;
    let s_stride = out_dim * (packed_k / 8);

    let mut w_segs = Vec::with_capacity(num_experts);
    let mut s_segs = Vec::with_capacity(num_experts);
    let mut gs2_host = vec![1.0f32; num_experts];
    for (e, g2_dst) in gs2_host.iter_mut().enumerate() {
        let wl = reader.tensor_loc(&format!("{prefix}.experts.{e}.{proj}.weight"))?;
        ensure!(wl.byte_len == q_stride);
        let wf = reader.shard_file(&wl.shard_path)?;
        w_segs.push(UploadSegment {
            file: wf,
            file_offset: wl.abs_offset,
            byte_len: wl.byte_len,
        });
        let sl = reader.tensor_loc(&format!("{prefix}.experts.{e}.{proj}.weight_scale"))?;
        ensure!(sl.byte_len == s_stride);
        let sf = reader.shard_file(&sl.shard_path)?;
        s_segs.push(UploadSegment {
            file: sf,
            file_offset: sl.abs_offset,
            byte_len: sl.byte_len,
        });
        let (_, g2_bytes) =
            reader.read_bytes(&format!("{prefix}.experts.{e}.{proj}.weight_scale_2"))?;
        ensure!(g2_bytes.len() >= 4);
        *g2_dst = f32::from_le_bytes([g2_bytes[0], g2_bytes[1], g2_bytes[2], g2_bytes[3]]);
    }
    let weight = uploader.upload_segments_u8(stream, &w_segs, num_experts * q_stride)?;
    let scale = uploader.upload_segments_u8(stream, &s_segs, num_experts * s_stride)?;
    let gs2 = stream.clone_htod(&gs2_host)?;
    Ok(GpuExpertWeight::Nvfp4Pe { weight, scale, gs2 })
}

fn upload_raw_mxfp4_experts_from_reader(
    stream: &Arc<CudaStream>,
    uploader: &mut PinnedStreamUploader,
    reader: &mut SafetensorsShardIndex,
    prefix: &str,
    proj: &str,
    num_experts: usize,
) -> Result<GpuExpertWeight> {
    let first_w = format!("{prefix}.experts.0.{proj}.weight");
    let w0 = reader.tensor_loc(&first_w)?;
    ensure!(w0.shape.len() == 2);
    let out_dim = w0.shape[0];
    let packed_k = w0.shape[1];
    let q_stride = out_dim * packed_k;
    let s_stride = out_dim * (packed_k / 16);

    let mut w_segs = Vec::with_capacity(num_experts);
    let mut s_segs = Vec::with_capacity(num_experts);
    for e in 0..num_experts {
        let wl = reader.tensor_loc(&format!("{prefix}.experts.{e}.{proj}.weight"))?;
        ensure!(wl.byte_len == q_stride);
        let wf = reader.shard_file(&wl.shard_path)?;
        w_segs.push(UploadSegment {
            file: wf,
            file_offset: wl.abs_offset,
            byte_len: wl.byte_len,
        });
        let sl = reader.tensor_loc(&format!("{prefix}.experts.{e}.{proj}.scale"))?;
        ensure!(sl.byte_len == s_stride);
        let sf = reader.shard_file(&sl.shard_path)?;
        s_segs.push(UploadSegment {
            file: sf,
            file_offset: sl.abs_offset,
            byte_len: sl.byte_len,
        });
    }
    let weight = uploader.upload_segments_u8(stream, &w_segs, num_experts * q_stride)?;
    let scale = uploader.upload_segments_u8(stream, &s_segs, num_experts * s_stride)?;
    Ok(GpuExpertWeight::Mxfp4 { weight, scale })
}

#[expect(
    clippy::too_many_lines,
    clippy::too_many_arguments,
    reason = "dispatches packed AbsVQ/QTIP/T16/NVFP4/MXFP4/BF16 MoE slabs from disk reader with optional hybrid T16 LRU cache"
)]
fn upload_moe_from_reader(
    stream: &Arc<CudaStream>,
    uploader: &mut PinnedStreamUploader,
    reader: &mut SafetensorsShardIndex,
    prefix: &str,
    num_experts: usize,
    packed_spec: Option<&crate::dsv41_pack::Dsv41LayerQuantSpec>,
    use_mxfp4_raw: bool,
    hybrid_ctx: Option<(&mut HostT16MmapPool, usize, usize, usize)>,
) -> Result<GpuMoeWeights> {
    let gate_weight =
        upload_linear_from_reader(stream, uploader, reader, &format!("{prefix}.gate"))?;
    let gate_bias_h = reader.load_f32_vec(&format!("{prefix}.gate.bias"))?;
    let gate_bias = stream.clone_htod(&gate_bias_h)?;
    let (experts_w1, experts_w2, experts_w3, hybrid_cache) =
        if let (Some(spec), Some((mmap_pool, cap_slots, d, inter))) = (packed_spec, hybrid_ctx)
            && let Some(host_store) = HostT16LayerStore::from_reader(
                reader,
                mmap_pool,
                prefix,
                spec,
                num_experts,
                d,
                inter,
            )?
        {
            let layer_hot = prefix
                .strip_prefix("layers.")
                .and_then(|s| s.split('.').next())
                .and_then(|s| s.parse::<usize>().ok())
                .and_then(|lid| mmap_pool.hot_order_for_layer(lid));
            let (cache, w1, w2, w3) =
                GpuT16ExpertCache::new_with_gpu_buffers(stream, host_store, cap_slots, layer_hot)?;
            (w1, w2, w3, Some(Arc::new(cache)))
        } else if let Some(spec) = packed_spec {
            (
                upload_packed_expert_from_reader(
                    stream,
                    uploader,
                    reader,
                    prefix,
                    "w1",
                    spec.w1,
                    spec.group_shift,
                )?,
                upload_packed_expert_from_reader(
                    stream,
                    uploader,
                    reader,
                    prefix,
                    "w2",
                    spec.w2,
                    spec.group_shift,
                )?,
                upload_packed_expert_from_reader(
                    stream,
                    uploader,
                    reader,
                    prefix,
                    "w3",
                    spec.w3,
                    spec.group_shift,
                )?,
                None,
            )
        } else if use_mxfp4_raw {
            (
                upload_raw_mxfp4_experts_from_reader(
                    stream,
                    uploader,
                    reader,
                    prefix,
                    "w1",
                    num_experts,
                )?,
                upload_raw_mxfp4_experts_from_reader(
                    stream,
                    uploader,
                    reader,
                    prefix,
                    "w2",
                    num_experts,
                )?,
                upload_raw_mxfp4_experts_from_reader(
                    stream,
                    uploader,
                    reader,
                    prefix,
                    "w3",
                    num_experts,
                )?,
                None,
            )
        } else if reader.contains(&format!("{prefix}.experts.0.w1.weight_scale")) {
            (
                upload_raw_nvfp4_experts_from_reader(
                    stream,
                    uploader,
                    reader,
                    prefix,
                    "w1",
                    num_experts,
                )?,
                upload_raw_nvfp4_experts_from_reader(
                    stream,
                    uploader,
                    reader,
                    prefix,
                    "w2",
                    num_experts,
                )?,
                upload_raw_nvfp4_experts_from_reader(
                    stream,
                    uploader,
                    reader,
                    prefix,
                    "w3",
                    num_experts,
                )?,
                None,
            )
        } else {
            (
                upload_raw_mxfp4_experts_from_reader(
                    stream,
                    uploader,
                    reader,
                    prefix,
                    "w1",
                    num_experts,
                )?,
                upload_raw_mxfp4_experts_from_reader(
                    stream,
                    uploader,
                    reader,
                    prefix,
                    "w2",
                    num_experts,
                )?,
                upload_raw_mxfp4_experts_from_reader(
                    stream,
                    uploader,
                    reader,
                    prefix,
                    "w3",
                    num_experts,
                )?,
                None,
            )
        };
    let shared_w1 = upload_linear_from_reader(
        stream,
        uploader,
        reader,
        &format!("{prefix}.shared_experts.w1"),
    )?;
    let shared_w2 = upload_linear_from_reader(
        stream,
        uploader,
        reader,
        &format!("{prefix}.shared_experts.w2"),
    )?;
    let shared_w3 = upload_linear_from_reader(
        stream,
        uploader,
        reader,
        &format!("{prefix}.shared_experts.w3"),
    )?;
    Ok(GpuMoeWeights {
        gate_weight,
        gate_bias,
        experts_w1,
        experts_w2,
        experts_w3,
        hybrid_cache,
        shared_w1,
        shared_w2,
        shared_w3,
    })
}

#[expect(
    clippy::too_many_lines,
    clippy::too_many_arguments,
    reason = "pinned double-buffered streaming CUDA upload of one full decoder layer (engram, attn, compressor, indexer, MoE, mHC)"
)]
pub(super) fn upload_layer_from_reader(
    stream: &Arc<CudaStream>,
    uploader: &mut PinnedStreamUploader,
    reader: &mut SafetensorsShardIndex,
    l: usize,
    cfg: &Dsv41Config,
    manifest: Option<&Dsv41QuantManifest>,
    engram_store: Option<&Arc<EngramDiskStore>>,
    stage_engram_layers: &[usize],
    hybrid_mmap_pool: &mut HostT16MmapPool,
    hybrid_slots: Option<usize>,
) -> Result<GpuLayerWeights> {
    let p = format!("layers.{l}");
    let hc = cfg.hc_mult;
    let d = cfg.hidden_size;

    let engram = if let (Some(hash_idx), Some(store)) = (
        cfg.engram_layer_ids.iter().position(|&x| x == l),
        engram_store,
    ) && reader.contains(&format!("{p}.engram.wkv.weight"))
    {
        let store = Arc::clone(store);
        let store_layer_idx = stage_engram_layers
            .iter()
            .position(|&x| x == l)
            .expect("engram layer in stage");
        let wkv_name = format!("{p}.engram.wkv");
        let wkv_loc = reader.tensor_loc(&format!("{wkv_name}.weight"))?;
        let in_dim = wkv_loc.shape[1];
        let wk =
            upload_linear_row_slice_from_reader(stream, uploader, reader, &wkv_name, 0, hc * d)?;
        let wv =
            upload_linear_row_slice_from_reader(stream, uploader, reader, &wkv_name, hc * d, d)?;
        let q_w = reader.load_f32_vec(&format!("{p}.engram.q_weight"))?;
        let k_w = reader.load_f32_vec(&format!("{p}.engram.k_weight"))?;
        let qk_prod: Vec<u16> = q_w
            .iter()
            .zip(&k_w)
            .map(|(&q, &k)| bf16::from_f32(q * k).to_bits())
            .collect();
        Some(GpuEngramWeights {
            layer_hash_index: hash_idx,
            table: Dsv41EngramTable::Disk {
                store,
                store_layer_idx,
                head_dim: cfg.engram_head_dim,
            },
            wk,
            wv,
            qk_weight: stream.clone_htod(&qk_prod)?,
            in_dim,
        })
    } else {
        None
    };

    let ap = format!("{p}.attn");
    let compressor = if cfg.is_kv_source(l) {
        let ratio = cfg.compress_ratio(l);
        let cp = format!("{ap}.compressor");
        let norm_f32 = reader.load_f32_vec(&format!("{cp}.norm.weight"))?;
        let norm_bf16 = stream.clone_htod(&f32_slice_to_bf16_bits(&norm_f32))?;
        let wkv = upload_linear_from_reader(stream, uploader, reader, &format!("{cp}.wkv"))?;
        let wgate = if ratio > 1 {
            Some(upload_linear_from_reader(
                stream,
                uploader,
                reader,
                &format!("{cp}.wgate"),
            )?)
        } else {
            None
        };
        Some(GpuCompressorWeights {
            norm_bf16,
            norm_f32,
            wkv,
            wgate,
        })
    } else {
        None
    };

    let indexer = if cfg.is_index_source(l) {
        let owns_k = cfg.is_kv_source(l);
        let ip = format!("{ap}.indexer");
        let wk = if owns_k {
            Some(upload_linear_from_reader(
                stream,
                uploader,
                reader,
                &format!("{ip}.wk"),
            )?)
        } else {
            None
        };
        let k_norm_bf16 = if owns_k {
            let kn = reader.load_f32_vec(&format!("{ip}.k_norm.weight"))?;
            Some(stream.clone_htod(&f32_slice_to_bf16_bits(&kn))?)
        } else {
            None
        };
        Some(GpuIndexerWeights {
            owns_k,
            wq_b: upload_linear_from_reader(stream, uploader, reader, &format!("{ip}.wq_b"))?,
            weights_proj: upload_linear_from_reader(
                stream,
                uploader,
                reader,
                &format!("{ip}.weights_proj"),
            )?,
            wk,
            k_norm_bf16,
        })
    } else {
        None
    };

    let attn = GpuAttentionWeights {
        attn_sink: stream.clone_htod(&reader.load_f32_vec(&format!("{ap}.attn_sink"))?)?,
        wq_a: upload_linear_from_reader(stream, uploader, reader, &format!("{ap}.wq_a"))?,
        q_norm: stream.clone_htod(&f32_slice_to_bf16_bits(
            &reader.load_f32_vec(&format!("{ap}.q_norm.weight"))?,
        ))?,
        wq_b: upload_linear_from_reader(stream, uploader, reader, &format!("{ap}.wq_b"))?,
        wkv: upload_linear_from_reader(stream, uploader, reader, &format!("{ap}.wkv"))?,
        kv_norm: stream.clone_htod(&f32_slice_to_bf16_bits(
            &reader.load_f32_vec(&format!("{ap}.kv_norm.weight"))?,
        ))?,
        wo_a_groups: upload_wo_a_groups_from_reader(
            stream,
            uploader,
            reader,
            &format!("{ap}.wo_a"),
            cfg.o_groups,
            cfg.o_lora_rank,
        )?,
        wo_b: upload_linear_from_reader(stream, uploader, reader, &format!("{ap}.wo_b"))?,
        compressor,
        indexer,
    };

    let packed_spec = manifest.and_then(|m| m.layers.get(&l));
    let (n_exp, _) = cfg.moe_counts_for_layer(l);
    let ffn = upload_moe_from_reader(
        stream,
        uploader,
        reader,
        &format!("{p}.ffn"),
        n_exp,
        packed_spec,
        false,
        hybrid_slots.map(|cap| {
            (
                hybrid_mmap_pool,
                cap,
                cfg.hidden_size,
                cfg.moe_intermediate_size,
            )
        }),
    )?;

    Ok(GpuLayerWeights {
        layer_id: l,
        engram,
        attn_norm: stream.clone_htod(&f32_slice_to_bf16_bits(
            &reader.load_f32_vec(&format!("{p}.attn_norm.weight"))?,
        ))?,
        attn,
        ffn_norm: stream.clone_htod(&f32_slice_to_bf16_bits(
            &reader.load_f32_vec(&format!("{p}.ffn_norm.weight"))?,
        ))?,
        ffn,
        hc_attn: upload_hc_from_reader(stream, reader, &format!("{p}.hc_attn"), hc, d)?,
        hc_ffn: upload_hc_from_reader(stream, reader, &format!("{p}.hc_ffn"), hc, d)?,
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "shared pinned streaming CUDA upload for DSpark mtp.* and DFly-2 model.layers.*"
)]
pub(super) fn upload_draft_layer_from_reader(
    stream: &Arc<CudaStream>,
    uploader: &mut PinnedStreamUploader,
    reader: &mut SafetensorsShardIndex,
    prefix: &str,
    num_experts: usize,
    o_groups: usize,
    o_lora_rank: usize,
    hc: usize,
    d: usize,
) -> Result<GpuDsparkLayerWeights> {
    upload_draft_layer_from_reader_with_spec(
        stream,
        uploader,
        reader,
        prefix,
        num_experts,
        o_groups,
        o_lora_rank,
        hc,
        d,
        None,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "shared pinned streaming CUDA upload for DSpark mtp.* (raw or packed T16/AbsVQ) and DFly-2 model.layers.*"
)]
pub(super) fn upload_draft_layer_from_reader_with_spec(
    stream: &Arc<CudaStream>,
    uploader: &mut PinnedStreamUploader,
    reader: &mut SafetensorsShardIndex,
    prefix: &str,
    num_experts: usize,
    o_groups: usize,
    o_lora_rank: usize,
    hc: usize,
    d: usize,
    packed_spec: Option<&crate::dsv41_pack::Dsv41LayerQuantSpec>,
) -> Result<GpuDsparkLayerWeights> {
    let ap = format!("{prefix}.attn");
    Ok(GpuDsparkLayerWeights {
        attn_norm: stream.clone_htod(&f32_slice_to_bf16_bits(
            &reader.load_f32_vec(&format!("{prefix}.attn_norm.weight"))?,
        ))?,
        attn_sink: stream.clone_htod(&reader.load_f32_vec(&format!("{ap}.attn_sink"))?)?,
        wq_a: upload_linear_from_reader(stream, uploader, reader, &format!("{ap}.wq_a"))?,
        q_norm: stream.clone_htod(&f32_slice_to_bf16_bits(
            &reader.load_f32_vec(&format!("{ap}.q_norm.weight"))?,
        ))?,
        wq_b: upload_linear_from_reader(stream, uploader, reader, &format!("{ap}.wq_b"))?,
        wkv: upload_linear_from_reader(stream, uploader, reader, &format!("{ap}.wkv"))?,
        kv_norm: stream.clone_htod(&f32_slice_to_bf16_bits(
            &reader.load_f32_vec(&format!("{ap}.kv_norm.weight"))?,
        ))?,
        wo_a_groups: upload_wo_a_groups_from_reader(
            stream,
            uploader,
            reader,
            &format!("{ap}.wo_a"),
            o_groups,
            o_lora_rank,
        )?,
        wo_b: upload_linear_from_reader(stream, uploader, reader, &format!("{ap}.wo_b"))?,
        ffn_norm: stream.clone_htod(&f32_slice_to_bf16_bits(
            &reader.load_f32_vec(&format!("{prefix}.ffn_norm.weight"))?,
        ))?,
        ffn: upload_moe_from_reader(
            stream,
            uploader,
            reader,
            &format!("{prefix}.ffn"),
            num_experts,
            packed_spec,
            false,
            None,
        )?,
        hc_attn: upload_hc_from_reader(stream, reader, &format!("{prefix}.hc_attn"), hc, d)?,
        hc_ffn: upload_hc_from_reader(stream, reader, &format!("{prefix}.hc_ffn"), hc, d)?,
    })
}

pub(super) struct RopeTableGpu {
    pub(super) inv_freq: Vec<f32>,
    max_pos: usize,
    pub(super) cos: CudaSlice<f32>,
    pub(super) sin: CudaSlice<f32>,
    pub(super) generation: u64,
}

impl RopeTableGpu {
    pub(super) fn new(
        stream: &Arc<CudaStream>,
        inv_freq: Vec<f32>,
        initial_max_pos: usize,
    ) -> Result<Self> {
        let max_pos = initial_max_pos.max(64);
        let (cos_h, sin_h) = Self::build_host_tables(&inv_freq, max_pos);
        Ok(Self {
            inv_freq,
            max_pos,
            cos: stream.clone_htod(&cos_h)?,
            sin: stream.clone_htod(&sin_h)?,
            generation: 0,
        })
    }

    fn build_host_tables(inv_freq: &[f32], max_pos: usize) -> (Vec<f32>, Vec<f32>) {
        let half = inv_freq.len();
        let mut cos = Vec::with_capacity(max_pos * half);
        let mut sin = Vec::with_capacity(max_pos * half);
        for p in 0..max_pos {
            let pf = p as f32;
            for &freq in inv_freq {
                let ang = pf * freq;
                cos.push(ang.cos());
                sin.push(ang.sin());
            }
        }
        (cos, sin)
    }

    pub(super) fn ensure_len(
        &mut self,
        stream: &Arc<CudaStream>,
        required_pos: usize,
    ) -> Result<()> {
        if required_pos <= self.max_pos {
            return Ok(());
        }
        let next_cap = required_pos.next_power_of_two().max(self.max_pos * 2);
        let (cos_h, sin_h) = Self::build_host_tables(&self.inv_freq, next_cap);
        self.cos = stream.clone_htod(&cos_h)?;
        self.sin = stream.clone_htod(&sin_h)?;
        self.max_pos = next_cap;
        self.generation = self.generation.wrapping_add(1);
        Ok(())
    }

    pub(super) fn gpu_bytes(&self) -> u64 {
        ((self.cos.len() + self.sin.len()) * size_of::<f32>()) as u64
    }
}
