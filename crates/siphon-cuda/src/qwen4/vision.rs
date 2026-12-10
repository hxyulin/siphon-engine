//! Qwen 4 MoE 27-layer CUDA vision tower (`Qwen3VLVisionModel` / `qwen4_moe_vision`).
//!
//! Encodes a preprocessed [`PreparedImage`] (`grid = [1, grid_h, grid_w]`, patches in
//! 2×2 spatial-merge order, 1536 values per patch) into `[tokens, 2048]` BF16 visual embeddings
//! ready to be scattered into Qwen 4's 4-stream hyper-connection residual.

use std::{
    collections::{BTreeMap, HashMap},
    sync::Arc,
};

use anyhow::{Context as _, ensure};
use cudarc::driver::{CudaSlice, CudaStream, CudaView, CudaViewMut};
use half::bf16;
use safetensors::Dtype;
use siphon::{Checkpoint, Qwen4VisionConfig, vision::PreparedImage};

use crate::{
    Gpu,
    gpu::{GraphCache, capture_graph},
    ops::{
        cublaslt::CublasLt,
        linear::{Gemm, Linear},
        qwen4::vision::{
            DEPTH, DIM, HEAD_DIM_PAD, HEADS, MERGER_DIM, MLP_DIM, OUT_DIM, PATCH_VALUES,
            POS_EMBED_COUNT, Qwen4VisionOps,
        },
    },
};

const LAYER_NORM_EPS: f32 = 1e-6;
const MERGE_UNIT: usize = 4;
const MAX_CACHED_VISION_GRAPHS: usize = 16;
const MIN_BUFFER_PATCHES: usize = 1024;
/// Maximum total patches packed into one multi-frame vision batch (~146 MiB scratch, safely
/// inside the 256 MiB vision scratch reserve).
const MAX_BATCH_PATCHES: usize = 4096;
/// Host-RAM LRU cache budget for encoded BF16 visual embeddings (zero GPU VRAM).
const MAX_EMBED_CACHE_BYTES: usize = 64 << 20;

type EmbedCacheKey = ([u8; 32], [usize; 3]);

#[derive(Debug, Default)]
struct EmbeddingCache {
    entries: HashMap<EmbedCacheKey, (u64, Vec<bf16>)>,
    bytes: usize,
    tick: u64,
}

impl EmbeddingCache {
    fn get(&mut self, key: &EmbedCacheKey) -> Option<&[bf16]> {
        self.tick = self.tick.wrapping_add(1);
        let tick = self.tick;
        let entry = self.entries.get_mut(key)?;
        entry.0 = tick;
        Some(entry.1.as_slice())
    }

    fn insert(&mut self, key: EmbedCacheKey, data: Vec<bf16>) {
        let entry_bytes = data.len() * std::mem::size_of::<bf16>();
        if entry_bytes == 0 || entry_bytes > MAX_EMBED_CACHE_BYTES / 2 {
            return;
        }
        if let Some((_, old)) = self.entries.remove(&key) {
            self.bytes = self
                .bytes
                .saturating_sub(old.len() * std::mem::size_of::<bf16>());
        }
        while self.bytes + entry_bytes > MAX_EMBED_CACHE_BYTES {
            let Some(oldest_key) = self
                .entries
                .iter()
                .min_by_key(|(_, (t, _))| *t)
                .map(|(k, _)| *k)
            else {
                break;
            };
            if let Some((_, evicted)) = self.entries.remove(&oldest_key) {
                self.bytes = self
                    .bytes
                    .saturating_sub(evicted.len() * std::mem::size_of::<bf16>());
            }
        }
        self.tick = self.tick.wrapping_add(1);
        self.bytes += entry_bytes;
        self.entries.insert(key, (self.tick, data));
    }
}

#[derive(Debug)]
struct BlockWeights {
    norm1_w: CudaSlice<bf16>,
    norm1_b: CudaSlice<bf16>,
    norm2_w: CudaSlice<bf16>,
    norm2_b: CudaSlice<bf16>,
    qkv_w: CudaSlice<bf16>,
    qkv_b: CudaSlice<bf16>,
    proj_w: CudaSlice<bf16>,
    proj_b: CudaSlice<bf16>,
    fc1_w: CudaSlice<bf16>,
    fc1_b: CudaSlice<bf16>,
    fc2_w: CudaSlice<bf16>,
    fc2_b: CudaSlice<bf16>,
}

#[derive(Debug)]
struct Buffers {
    max_patches: usize,
    /// F32 upload staging for raw patches `[max_patches, 1536]`.
    patches_f32: CudaSlice<f32>,
    /// BF16 patches `[max_patches, 1536]`.
    patches_bf16: CudaSlice<bf16>,
    /// F32 residual stream `[max_patches, 1152]`.
    x: CudaSlice<f32>,
    /// BF16 normalized input / attention output / MLP output `[max_patches, 1152]`.
    xn: CudaSlice<bf16>,
    /// BF16 secondary `[max_patches, 1152]` buffer (attention output before proj / proj output).
    aux: CudaSlice<bf16>,
    /// BF16 wide scratch `[max_patches, 4304]` (also used for fused QKV `[S, 3456]` and merger `[S/4, 4608]`).
    wide: CudaSlice<bf16>,
    /// Head-major padded Q/K/V `[16, max_patches, 80]`.
    q_hm: CudaSlice<bf16>,
    k_hm: CudaSlice<bf16>,
    v_hm: CudaSlice<bf16>,
    /// Projected visual embeddings `[max_patches / 4, 2048]` (stable target for CUDA graph capture).
    out: CudaSlice<bf16>,
}

impl Buffers {
    fn new(stream: &Arc<CudaStream>, max_patches: usize) -> anyhow::Result<Self> {
        let hm = HEADS * max_patches * HEAD_DIM_PAD;
        let max_tokens = max_patches.div_ceil(MERGE_UNIT);
        let wide_elems = (max_patches * MLP_DIM).max(max_tokens * MERGER_DIM);
        Ok(Self {
            max_patches,
            patches_f32: stream.alloc_zeros(max_patches * PATCH_VALUES)?,
            patches_bf16: stream.alloc_zeros(max_patches * PATCH_VALUES)?,
            x: stream.alloc_zeros(max_patches * DIM)?,
            xn: stream.alloc_zeros(max_patches * DIM)?,
            aux: stream.alloc_zeros(max_patches * DIM)?,
            wide: stream.alloc_zeros(wide_elems)?,
            q_hm: stream.alloc_zeros(hm)?,
            k_hm: stream.alloc_zeros(hm)?,
            v_hm: stream.alloc_zeros(hm)?,
            out: stream.alloc_zeros(max_tokens * OUT_DIM)?,
        })
    }
}

/// Loaded Qwen 4 27-layer CUDA vision encoder (~852 MiB BF16 weights).
#[derive(Debug)]
pub struct Qwen4VisionTower {
    stream: Arc<CudaStream>,
    ops: Qwen4VisionOps,
    cublaslt: Option<CublasLt>,
    linear: Linear,
    patch_w: CudaSlice<bf16>,
    patch_b: CudaSlice<bf16>,
    pos_embed: CudaSlice<bf16>,
    blocks: Vec<BlockWeights>,
    merger_norm_w: CudaSlice<bf16>,
    merger_norm_b: CudaSlice<bf16>,
    merger_fc1_w: CudaSlice<bf16>,
    merger_fc1_b: CudaSlice<bf16>,
    merger_fc2_w: CudaSlice<bf16>,
    merger_fc2_b: CudaSlice<bf16>,
    buffers: Option<Buffers>,
    graphs: GraphCache<(usize, usize, usize)>,
    embed_cache: EmbeddingCache,
}

struct Loader<'a> {
    checkpoint: &'a Checkpoint,
    stream: &'a Arc<CudaStream>,
}

impl Loader<'_> {
    fn bf16(&self, rel_name: &str, expected_elems: usize) -> anyhow::Result<CudaSlice<bf16>> {
        let name = format!("model.visual.{rel_name}");
        let entry = self
            .checkpoint
            .get(&name)
            .with_context(|| format!("{name} missing from Qwen 4 checkpoint"))?;
        ensure!(
            entry.dtype == Dtype::BF16,
            "{name} has dtype {:?}, expected BF16",
            entry.dtype
        );
        let actual_elems: usize = entry.shape.iter().product();
        ensure!(
            actual_elems == expected_elems,
            "{name} has {actual_elems} elems (shape {:?}), expected {expected_elems}",
            entry.shape
        );
        let values: Vec<bf16> = self
            .checkpoint
            .bytes(entry)
            .as_chunks()
            .0
            .iter()
            .map(|b| bf16::from_le_bytes(*b))
            .collect();
        self.stream
            .clone_htod(&values)
            .with_context(|| format!("uploading {name}"))
    }
}

impl Qwen4VisionTower {
    /// Approximate VRAM footprint of Qwen 4's BF16 vision weights plus typical activation buffers.
    pub const RESERVED_VRAM_BYTES: usize = 1024usize << 20; // ~852 MiB weights + ~172 MiB scratch

    /// Loads `model.visual.*` from `checkpoint` onto `gpu`.
    ///
    /// # Errors
    ///
    /// Returns an error if the checkpoint has no Qwen 4 vision tower, dimensions mismatch
    /// the compiled kernels, or CUDA allocation/upload fails.
    pub fn load(
        gpu: &Gpu,
        checkpoint: &Checkpoint,
        config: &Qwen4VisionConfig,
    ) -> anyhow::Result<Self> {
        ensure!(
            config.depth == DEPTH,
            "vision depth {} != {DEPTH}",
            config.depth
        );
        ensure!(
            config.hidden_size == DIM,
            "vision hidden_size {} != {DIM}",
            config.hidden_size
        );
        ensure!(
            config.num_heads == HEADS,
            "vision num_heads {} != {HEADS}",
            config.num_heads
        );
        ensure!(
            config.intermediate_size == MLP_DIM,
            "vision intermediate_size {} != {MLP_DIM}",
            config.intermediate_size
        );
        ensure!(
            config.out_hidden_size == OUT_DIM,
            "vision out_hidden_size {} != {OUT_DIM}",
            config.out_hidden_size
        );
        ensure!(
            config.num_position_embeddings == POS_EMBED_COUNT,
            "vision num_position_embeddings {} != {POS_EMBED_COUNT}",
            config.num_position_embeddings
        );
        ensure!(
            config.patch_values() == PATCH_VALUES,
            "vision patch_values {} != {PATCH_VALUES}",
            config.patch_values()
        );
        ensure!(
            config.deepstack_visual_indexes.is_empty(),
            "deepstack visual indexes are not supported yet"
        );

        let stream = Arc::clone(gpu.stream());
        let ctx = gpu.context();
        let loader = Loader {
            checkpoint,
            stream: &stream,
        };
        let patch_w = loader.bf16("patch_embed.proj.weight", DIM * PATCH_VALUES)?;
        let patch_b = loader.bf16("patch_embed.proj.bias", DIM)?;
        let pos_embed = loader.bf16("pos_embed.weight", POS_EMBED_COUNT * DIM)?;

        let mut blocks = Vec::with_capacity(DEPTH);
        for i in 0..DEPTH {
            let p = format!("blocks.{i}");
            blocks.push(BlockWeights {
                norm1_w: loader.bf16(&format!("{p}.norm1.weight"), DIM)?,
                norm1_b: loader.bf16(&format!("{p}.norm1.bias"), DIM)?,
                norm2_w: loader.bf16(&format!("{p}.norm2.weight"), DIM)?,
                norm2_b: loader.bf16(&format!("{p}.norm2.bias"), DIM)?,
                qkv_w: loader.bf16(&format!("{p}.attn.qkv.weight"), 3 * DIM * DIM)?,
                qkv_b: loader.bf16(&format!("{p}.attn.qkv.bias"), 3 * DIM)?,
                proj_w: loader.bf16(&format!("{p}.attn.proj.weight"), DIM * DIM)?,
                proj_b: loader.bf16(&format!("{p}.attn.proj.bias"), DIM)?,
                fc1_w: loader.bf16(&format!("{p}.mlp.linear_fc1.weight"), MLP_DIM * DIM)?,
                fc1_b: loader.bf16(&format!("{p}.mlp.linear_fc1.bias"), MLP_DIM)?,
                fc2_w: loader.bf16(&format!("{p}.mlp.linear_fc2.weight"), DIM * MLP_DIM)?,
                fc2_b: loader.bf16(&format!("{p}.mlp.linear_fc2.bias"), DIM)?,
            });
        }

        let merger_norm_w = loader.bf16("merger.norm.weight", DIM)?;
        let merger_norm_b = loader.bf16("merger.norm.bias", DIM)?;
        let merger_fc1_w = loader.bf16("merger.linear_fc1.weight", MERGER_DIM * MERGER_DIM)?;
        let merger_fc1_b = loader.bf16("merger.linear_fc1.bias", MERGER_DIM)?;
        let merger_fc2_w = loader.bf16("merger.linear_fc2.weight", OUT_DIM * MERGER_DIM)?;
        let merger_fc2_b = loader.bf16("merger.linear_fc2.bias", OUT_DIM)?;

        let cublaslt = CublasLt::new(&stream).ok();
        Ok(Self {
            stream,
            ops: Qwen4VisionOps::load(ctx)?,
            cublaslt,
            linear: Linear::load(ctx)?,
            patch_w,
            patch_b,
            pos_embed,
            blocks,
            merger_norm_w,
            merger_norm_b,
            merger_fc1_w,
            merger_fc1_b,
            merger_fc2_w,
            merger_fc2_b,
            buffers: None,
            graphs: GraphCache::default(),
            embed_cache: EmbeddingCache::default(),
        })
    }

    fn gemm_bf16(
        &self,
        weight: &CudaSlice<bf16>,
        input: &CudaView<'_, bf16>,
        out: &mut CudaViewMut<'_, bf16>,
        m: usize,
        n: usize,
        k: usize,
    ) -> anyhow::Result<()> {
        if let Some(lt) = &self.cublaslt {
            lt.gemm_bf16(&self.stream, weight, input, out, m, n, k)
        } else {
            self.linear
                .gemm_bf16(&self.stream, &mut [Gemm::new(weight, input, out)], m)
        }
    }

    /// Pre-allocates baseline activation buffers (`1024` patches = 512×512) and primes
    /// cuBLASLt kernels with a minimal 4-patch pass so the first served image incurs no
    /// cold-start latency.
    ///
    /// # Errors
    ///
    /// Returns an error if CUDA allocation or kernel launch fails.
    pub fn warmup(&mut self) -> anyhow::Result<()> {
        if self.buffers.is_none() {
            self.buffers = Some(Buffers::new(&self.stream, MIN_BUFFER_PATCHES)?);
        }
        let mut buffers = self.buffers.take().expect("buffers initialized");
        let res = self.launch_encode_body(&mut buffers, 4 * PATCH_VALUES, 1, 2, 2, 1);
        self.buffers = Some(buffers);
        res?;
        self.stream.synchronize()?;
        Ok(())
    }

    /// Encodes one preprocessed image (or video temporal frame) into `[tokens, 2048]` BF16.
    ///
    /// # Errors
    ///
    /// Returns an error if the patch geometry is invalid or any CUDA launch fails.
    pub fn encode(&mut self, image: &PreparedImage) -> anyhow::Result<CudaSlice<bf16>> {
        let mut out = self.encode_batch(&[image])?;
        Ok(out.pop().expect("single image batch returns one slice"))
    }

    /// Encodes a homogeneous batch of preprocessed images/video frames sharing identical
    /// `[1, grid_h, grid_w]` dimensions in chunked batched GPU passes (up to `MAX_BATCH_PATCHES`
    /// patches per pass), returning one `[tokens, 2048]` BF16 device slice per input image.
    ///
    /// # Errors
    ///
    /// Returns an error if any patch geometry is invalid, grids do not match, or any CUDA launch fails.
    pub fn encode_batch(
        &mut self,
        images: &[&PreparedImage],
    ) -> anyhow::Result<Vec<CudaSlice<bf16>>> {
        if images.is_empty() {
            return Ok(Vec::new());
        }
        let [frames0, grid_h, grid_w] = images[0].grid;
        ensure!(
            frames0 == 1
                && grid_h > 0
                && grid_w > 0
                && grid_h.is_multiple_of(2)
                && grid_w.is_multiple_of(2),
            "expected single-frame even patch grid [1, H, W], got {:?}",
            images[0].grid
        );
        let frame_patches = grid_h * grid_w;
        let frame_payload = frame_patches * PATCH_VALUES;
        for img in images {
            ensure!(
                img.grid == [1, grid_h, grid_w],
                "encode_batch requires identical grids: expected [1, {grid_h}, {grid_w}], got {:?}",
                img.grid
            );
            ensure!(
                img.patches.len() == frame_payload,
                "patch payload len {} != {frame_patches} * {PATCH_VALUES}",
                img.patches.len()
            );
        }
        let max_chunk_frames = (MAX_BATCH_PATCHES / frame_patches).max(1);
        let mut results = Vec::with_capacity(images.len());
        let mut staging: Vec<f32> = Vec::new();
        for chunk in images.chunks(max_chunk_frames) {
            let batch = chunk.len();
            let total_patches = batch * frame_patches;
            let tokens_per_frame = frame_patches / MERGE_UNIT;
            if self
                .buffers
                .as_ref()
                .is_none_or(|b| b.max_patches < total_patches)
            {
                self.graphs.clear();
                self.buffers = None;
                self.buffers = Some(Buffers::new(
                    &self.stream,
                    total_patches.max(MIN_BUFFER_PATCHES),
                )?);
            }
            let host_slice: &[f32] = if batch == 1 {
                &chunk[0].patches
            } else {
                staging.clear();
                staging.reserve(batch * frame_payload);
                for img in chunk {
                    staging.extend_from_slice(&img.patches);
                }
                &staging
            };
            let mut buffers = self.buffers.take().expect("buffers initialized");
            let mut graphs = std::mem::take(&mut self.graphs);
            let chunk_res = self.encode_batch_with_buffers(
                &mut buffers,
                &mut graphs,
                host_slice,
                batch,
                grid_h,
                grid_w,
                tokens_per_frame,
            );
            self.buffers = Some(buffers);
            self.graphs = graphs;
            results.extend(chunk_res?);
        }
        Ok(results)
    }

    /// Encodes a heterogeneous list of images / video frame pairs using the zero-VRAM host
    /// embedding LRU cache for hits and batched GPU execution grouped by `(grid_h, grid_w)` for
    /// misses. Returns `(embeddings_in_input_order, cache_hits)`.
    ///
    /// # Errors
    ///
    /// Returns an error if any image geometry is invalid or any CUDA launch/copy fails.
    pub fn encode_many_cached(
        &mut self,
        images: &[&PreparedImage],
    ) -> anyhow::Result<(Vec<CudaSlice<bf16>>, usize)> {
        if images.is_empty() {
            return Ok((Vec::new(), 0));
        }
        let mut slots: Vec<Option<CudaSlice<bf16>>> = (0..images.len()).map(|_| None).collect();
        let mut cache_hits = 0usize;
        // Group misses by `(grid_h, grid_w)` for batched execution; deduplicate identical
        // `(hash, grid)` items within the same request too.
        let mut unique_misses: HashMap<EmbedCacheKey, usize> = HashMap::new();
        let mut duplicate_targets: Vec<(usize, usize)> = Vec::new();
        let mut by_grid: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();

        for (idx, &img) in images.iter().enumerate() {
            let key = (img.hash, img.grid);
            if let Some(cached) = self.embed_cache.get(&key) {
                let dev = self.stream.clone_htod(cached)?;
                slots[idx] = Some(dev);
                cache_hits += 1;
                continue;
            }
            if let Some(&first_idx) = unique_misses.get(&key) {
                duplicate_targets.push((idx, first_idx));
                cache_hits += 1;
                continue;
            }
            unique_misses.insert(key, idx);
            by_grid
                .entry((img.grid[1], img.grid[2]))
                .or_default()
                .push(idx);
        }

        let mut newly_encoded: Vec<(EmbedCacheKey, usize)> = Vec::new();
        for indices in by_grid.into_values() {
            let batch_imgs: Vec<&PreparedImage> = indices.iter().map(|&i| images[i]).collect();
            let batch_outs = self.encode_batch(&batch_imgs)?;
            for (idx, dev) in indices.into_iter().zip(batch_outs) {
                let key = (images[idx].hash, images[idx].grid);
                slots[idx] = Some(dev);
                newly_encoded.push((key, idx));
            }
        }

        // Copy duplicate items within the same request directly on the GPU.
        for (dst_idx, src_idx) in duplicate_targets {
            let src = slots[src_idx]
                .as_ref()
                .expect("primary miss encoded before duplicate copy");
            // SAFETY: `memcpy_dtod` immediately overwrites all elements on `stream`.
            let mut dst: CudaSlice<bf16> = unsafe { self.stream.alloc(src.len())? };
            self.stream.memcpy_dtod(src, &mut dst)?;
            slots[dst_idx] = Some(dst);
        }

        // Populate host embedding LRU cache for newly encoded items (skip oversized single items).
        for (key, idx) in newly_encoded {
            if let Some(dev) = &slots[idx] {
                let bytes = dev.len() * std::mem::size_of::<bf16>();
                if bytes <= MAX_EMBED_CACHE_BYTES / 2 {
                    let host = self.stream.clone_dtoh(dev)?;
                    self.embed_cache.insert(key, host);
                }
            }
        }

        let out = slots
            .into_iter()
            .map(|s| s.expect("every vision slot populated"))
            .collect();
        Ok((out, cache_hits))
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "runs one contiguous batched vision pass with CUDA graph capture"
    )]
    fn encode_batch_with_buffers(
        &self,
        buf: &mut Buffers,
        graphs: &mut GraphCache<(usize, usize, usize)>,
        patches_host: &[f32],
        batch: usize,
        grid_h: usize,
        grid_w: usize,
        tokens_per_frame: usize,
    ) -> anyhow::Result<Vec<CudaSlice<bf16>>> {
        let stream = &self.stream;
        let total_tokens = batch * tokens_per_frame;

        // Upload F32 patches into the stable device staging buffer.
        let mut p_f32 = buf.patches_f32.slice_mut(0..patches_host.len());
        stream.memcpy_htod(patches_host, &mut p_f32)?;

        let key = (batch, grid_h, grid_w);
        if graphs.contains_key(&key) {
            graphs.launch(&key)?;
        } else {
            if graphs.len() >= MAX_CACHED_VISION_GRAPHS {
                graphs.clear();
            }
            // Prime cuBLASLt heuristic cache outside graph capture on first encounter of a shape.
            self.launch_encode_body(buf, patches_host.len(), batch, grid_h, grid_w, total_tokens)?;
            let label = format!("qwen4_vision_{batch}x{grid_h}x{grid_w}");
            if let Ok(graph) = capture_graph(stream, &label, || {
                self.launch_encode_body(
                    buf,
                    patches_host.len(),
                    batch,
                    grid_h,
                    grid_w,
                    total_tokens,
                )
            }) {
                graphs.insert(key, graph);
            }
        }

        let elems_per_frame = tokens_per_frame * OUT_DIM;
        let mut outs = Vec::with_capacity(batch);
        for b in 0..batch {
            // SAFETY: `memcpy_dtod` immediately overwrites all `elems_per_frame` elements on `stream`.
            let mut out: CudaSlice<bf16> = unsafe { stream.alloc(elems_per_frame)? };
            stream.memcpy_dtod(
                &buf.out
                    .slice(b * elems_per_frame..(b + 1) * elems_per_frame),
                &mut out,
            )?;
            outs.push(out);
        }
        Ok(outs)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "single-pass vision tower execution keeps CUDA graph capture order explicit"
    )]
    fn launch_encode_body(
        &self,
        buf: &mut Buffers,
        patches_len: usize,
        batch: usize,
        grid_h: usize,
        grid_w: usize,
        tokens: usize,
    ) -> anyhow::Result<()> {
        let stream = &self.stream;
        let frame_seq = grid_h * grid_w;
        let rows = batch * frame_seq;

        // 1. F32 -> BF16 -> patch_embed GEMM -> fused pos_embed + LN1.
        let p_f32_ro = buf.patches_f32.slice(0..patches_len);
        let mut p_bf16 = buf.patches_bf16.slice_mut(0..patches_len);
        self.ops.f32_to_bf16(stream, &p_f32_ro, &mut p_bf16)?;

        let p_bf16_ro = buf.patches_bf16.slice(0..patches_len);
        let mut patch_out = buf.aux.slice_mut(0..rows * DIM);
        self.gemm_bf16(
            &self.patch_w,
            &p_bf16_ro,
            &mut patch_out,
            rows,
            DIM,
            PATCH_VALUES,
        )?;

        let patch_out_ro = buf.aux.slice(0..rows * DIM);
        let mut x = buf.x.slice_mut(0..rows * DIM);
        let mut xn = buf.xn.slice_mut(0..rows * DIM);
        self.ops.embed(
            stream,
            &patch_out_ro,
            &self.patch_b,
            &self.pos_embed,
            &self.blocks[0].norm1_w,
            &self.blocks[0].norm1_b,
            rows,
            grid_h,
            grid_w,
            LAYER_NORM_EPS,
            &mut x,
            &mut xn,
        )?;

        // 2. 27 Vision Transformer blocks.
        let hm_len = HEADS * rows * HEAD_DIM_PAD;
        for (i, blk) in self.blocks.iter().enumerate() {
            // QKV GEMM: xn[rows, 1152] -> wide[rows, 3456]
            let xn_ro = buf.xn.slice(0..rows * DIM);
            let mut qkv = buf.wide.slice_mut(0..rows * 3 * DIM);
            self.gemm_bf16(&blk.qkv_w, &xn_ro, &mut qkv, rows, 3 * DIM, DIM)?;

            // QKV bias + 2D RoPE + Q scale -> head-major padded [16, rows, 80]
            let qkv_ro = buf.wide.slice(0..rows * 3 * DIM);
            let mut q_hm = buf.q_hm.slice_mut(0..hm_len);
            let mut k_hm = buf.k_hm.slice_mut(0..hm_len);
            let mut v_hm = buf.v_hm.slice_mut(0..hm_len);
            self.ops.qkv_rope(
                stream, &qkv_ro, &blk.qkv_b, &mut q_hm, &mut k_hm, &mut v_hm, rows, grid_h, grid_w,
            )?;

            // Bidirectional FlashAttention -> aux[rows, 1152]
            let q_ro = buf.q_hm.slice(0..hm_len);
            let k_ro = buf.k_hm.slice(0..hm_len);
            let v_ro = buf.v_hm.slice(0..hm_len);
            let mut attn_out = buf.aux.slice_mut(0..rows * DIM);
            self.ops.attention_batched(
                stream,
                &q_ro,
                &k_ro,
                &v_ro,
                &mut attn_out,
                frame_seq,
                batch,
            )?;

            // Output projection -> xn[rows, 1152]
            let attn_ro = buf.aux.slice(0..rows * DIM);
            let mut proj_out = buf.xn.slice_mut(0..rows * DIM);
            self.gemm_bf16(&blk.proj_w, &attn_ro, &mut proj_out, rows, DIM, DIM)?;

            // Residual + LN2 -> aux[rows, 1152]
            let proj_ro = buf.xn.slice(0..rows * DIM);
            let mut x = buf.x.slice_mut(0..rows * DIM);
            let mut ln2_out = buf.aux.slice_mut(0..rows * DIM);
            self.ops.residual_norm(
                stream,
                &mut x,
                Some(&proj_ro),
                Some(&blk.proj_b),
                Some((&blk.norm2_w, &blk.norm2_b)),
                rows,
                LAYER_NORM_EPS,
                &mut ln2_out,
            )?;

            // MLP fc1 -> gelu_tanh -> fc2
            let ln2_ro = buf.aux.slice(0..rows * DIM);
            let mut mlp_hid = buf.wide.slice_mut(0..rows * MLP_DIM);
            self.gemm_bf16(&blk.fc1_w, &ln2_ro, &mut mlp_hid, rows, MLP_DIM, DIM)?;
            self.ops
                .gelu_tanh(stream, &mut mlp_hid, Some(&blk.fc1_b), MLP_DIM)?;

            let mlp_ro = buf.wide.slice(0..rows * MLP_DIM);
            let mut mlp_out = buf.aux.slice_mut(0..rows * DIM);
            self.gemm_bf16(&blk.fc2_w, &mlp_ro, &mut mlp_out, rows, DIM, MLP_DIM)?;

            // Residual + next block's LN1 (or merger.norm after the last block) -> xn[rows, 1152]
            let (next_w, next_b) = if i + 1 < DEPTH {
                (&self.blocks[i + 1].norm1_w, &self.blocks[i + 1].norm1_b)
            } else {
                (&self.merger_norm_w, &self.merger_norm_b)
            };
            let mlp_out_ro = buf.aux.slice(0..rows * DIM);
            let mut x = buf.x.slice_mut(0..rows * DIM);
            let mut next_in = buf.xn.slice_mut(0..rows * DIM);
            self.ops.residual_norm(
                stream,
                &mut x,
                Some(&mlp_out_ro),
                Some(&blk.fc2_b),
                Some((next_w, next_b)),
                rows,
                LAYER_NORM_EPS,
                &mut next_in,
            )?;
        }

        // 3. Spatial 2x2 merger: xn[rows, 1152] is already in 2x2 merge-block order -> [tokens, 4608]!
        let merged_in = buf.xn.slice(0..tokens * MERGER_DIM);
        let mut fc1_out = buf.wide.slice_mut(0..tokens * MERGER_DIM);
        self.gemm_bf16(
            &self.merger_fc1_w,
            &merged_in,
            &mut fc1_out,
            tokens,
            MERGER_DIM,
            MERGER_DIM,
        )?;
        self.ops
            .gelu_erf(stream, &mut fc1_out, Some(&self.merger_fc1_b), MERGER_DIM)?;

        let fc1_ro = buf.wide.slice(0..tokens * MERGER_DIM);
        let mut out_view = buf.out.slice_mut(0..tokens * OUT_DIM);
        self.gemm_bf16(
            &self.merger_fc2_w,
            &fc1_ro,
            &mut out_view,
            tokens,
            OUT_DIM,
            MERGER_DIM,
        )?;
        self.ops
            .add_bias(stream, &mut out_view, &self.merger_fc2_b, OUT_DIM)?;
        Ok(())
    }
}
