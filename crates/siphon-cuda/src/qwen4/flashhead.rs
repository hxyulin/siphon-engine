//! FlashHead: training-free semantic spherical K-means clustering of Qwen 4's `lm_head`
//! (`[vocab, 2048]`) for fast language-agnostic MTP speculative drafting.
//!
//! At model load time, the `lm_head` rows are recursively split on GPU via spherical K-means
//! until every cluster has `<= 512` tokens (`~1,150` clusters for Qwen4-35B-A3B's `248,320`
//! vocabulary), then cached to `/tmp/siphon_flashhead_v1_<vocab>_<hash>.bin` (`< 5 ms` reload).
//! At MTP draft time, a single L2-resident FP8 centroid GEMV (~2.3 MiB) + 1-CTA bitonic sort
//! picks the top-scored clusters up to a fixed tile budget (`budget_tiles * 16` tokens, default
//! `24,576` tokens = 9.9% of vocab), feeding coalesced 512-byte warp loads into the unpermuted
//! NVFP4 `lm_head` (~3.5 MiB total extra VRAM, zero weight duplication, 100% lossless via
//! exact target verification).

use std::{
    collections::VecDeque,
    path::{Path, PathBuf},
    sync::Arc,
};

use anyhow::{Context as _, bail};
use cudarc::driver::{CudaSlice, CudaStream};
use half::bf16;

use crate::{
    ops::qwen4::Qwen4Ops,
    qwen4::model::{Bf16Proj, DenseLinear},
};

/// Default FlashHead tile budget (`1,024` tiles × 16 = `16,384` tokens, 6.6% of 248K vocab).
/// Override via `SIPHON_FLASHHEAD_TILES=<N>` (`0` disables FlashHead and falls back to the
/// static 96K shortlist).
pub(crate) const DEFAULT_FLASHHEAD_TILES: usize = 1_024;

/// Maximum cluster count supported by `qwen4_flashhead_pick_tiles`'s in-SMEM bitonic sort.
const MAX_CLUSTERS: usize = 2_048;

/// Maximum tokens per leaf cluster before recursive spherical splitting.
const MAX_CLUSTER_SIZE: usize = 512;

/// Binary cache header magic.
const CACHE_MAGIC: [u8; 8] = *b"SFHD0001";

/// Device buffers for FlashHead semantic cluster selection during MTP drafting.
pub(crate) struct MtpFlashHead {
    pub(crate) centroids_q: CudaSlice<u8>,
    pub(crate) centroids_s: CudaSlice<f32>,
    pub(crate) cluster_tile_start: CudaSlice<i32>,
    pub(crate) cluster_tile_count: CudaSlice<i32>,
    pub(crate) vocab_id_perm: CudaSlice<i32>,
    pub(crate) centroid_scores: CudaSlice<bf16>,
    pub(crate) active_tiles: CudaSlice<i32>,
    pub(crate) cand_ids_scratch: CudaSlice<i32>,
    pub(crate) num_clusters: usize,
    pub(crate) budget_tiles: usize,
}

/// Deterministic SplitMix64 PRNG for repeatable K-means seeding.
struct SplitMix64(u64);

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound.max(1)
    }
}

struct CachedIndex {
    num_clusters: usize,
    centroids_bf16: Vec<bf16>,
    cluster_tile_start: Vec<i32>,
    cluster_tile_count: Vec<i32>,
    vocab_id_perm: Vec<i32>,
}

fn flashhead_budget_tiles(vocab: usize) -> usize {
    if let Ok(raw) = std::env::var("SIPHON_FLASHHEAD_TILES")
        && let Ok(v) = raw.trim().parse::<usize>()
    {
        return v.min(vocab.div_ceil(16));
    }
    if vocab <= 65_536 {
        return 0;
    }
    DEFAULT_FLASHHEAD_TILES.min(vocab.div_ceil(16))
}

fn fnv1a_64(bytes: &[u8], init: u64) -> u64 {
    let mut h = init;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn cache_path(vocab: usize, fingerprint: u64) -> PathBuf {
    std::env::temp_dir().join(format!(
        "siphon_flashhead_v1_{vocab}_{fingerprint:016x}.bin"
    ))
}

fn read_u32(data: &[u8], off: &mut usize) -> anyhow::Result<u32> {
    let end = off.checked_add(4).context("cache offset overflow")?;
    let bytes: [u8; 4] = data
        .get(*off..end)
        .context("truncated FlashHead cache")?
        .try_into()?;
    *off = end;
    Ok(u32::from_le_bytes(bytes))
}

fn load_cache(path: &Path, expected_vocab: usize) -> anyhow::Result<Option<CachedIndex>> {
    let Ok(data) = std::fs::read(path) else {
        return Ok(None);
    };
    if data.len() < 20 || data[..8] != CACHE_MAGIC {
        return Ok(None);
    }
    let mut off = 8usize;
    let vocab = read_u32(&data, &mut off)? as usize;
    let num_clusters = read_u32(&data, &mut off)? as usize;
    let total_tiles = read_u32(&data, &mut off)? as usize;
    if vocab != expected_vocab
        || num_clusters == 0
        || num_clusters > MAX_CLUSTERS
        || total_tiles == 0
    {
        return Ok(None);
    }
    let c_elems = num_clusters * 2048;
    let perm_elems = total_tiles * 16;
    let expected_len = 20 + c_elems * 2 + num_clusters * 8 + perm_elems * 4;
    if data.len() != expected_len {
        return Ok(None);
    }

    let mut centroids_bf16 = Vec::with_capacity(c_elems);
    for &chunk in data[off..off + c_elems * 2].as_chunks::<2>().0 {
        centroids_bf16.push(bf16::from_le_bytes(chunk));
    }
    off += c_elems * 2;

    let mut cluster_tile_start = Vec::with_capacity(num_clusters);
    for _ in 0..num_clusters {
        cluster_tile_start.push(read_u32(&data, &mut off)?.cast_signed());
    }
    let mut cluster_tile_count = Vec::with_capacity(num_clusters);
    for _ in 0..num_clusters {
        cluster_tile_count.push(read_u32(&data, &mut off)?.cast_signed());
    }
    let mut vocab_id_perm = Vec::with_capacity(perm_elems);
    for _ in 0..perm_elems {
        vocab_id_perm.push(read_u32(&data, &mut off)?.cast_signed());
    }

    Ok(Some(CachedIndex {
        num_clusters,
        centroids_bf16,
        cluster_tile_start,
        cluster_tile_count,
        vocab_id_perm,
    }))
}

fn save_cache(path: &Path, vocab: usize, idx: &CachedIndex) -> anyhow::Result<()> {
    let total_tiles = idx.vocab_id_perm.len() / 16;
    let total_bytes =
        20 + idx.centroids_bf16.len() * 2 + idx.num_clusters * 8 + idx.vocab_id_perm.len() * 4;
    let mut buf = Vec::with_capacity(total_bytes);
    buf.extend_from_slice(&CACHE_MAGIC);
    buf.extend_from_slice(&u32::try_from(vocab)?.to_le_bytes());
    buf.extend_from_slice(&u32::try_from(idx.num_clusters)?.to_le_bytes());
    buf.extend_from_slice(&u32::try_from(total_tiles)?.to_le_bytes());
    for &v in &idx.centroids_bf16 {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    for &v in &idx.cluster_tile_start {
        buf.extend_from_slice(&v.cast_unsigned().to_le_bytes());
    }
    for &v in &idx.cluster_tile_count {
        buf.extend_from_slice(&v.cast_unsigned().to_le_bytes());
    }
    for &v in &idx.vocab_id_perm {
        buf.extend_from_slice(&v.cast_unsigned().to_le_bytes());
    }
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, &buf)?;
    let _ = std::fs::rename(&tmp, path);
    Ok(())
}

/// Runs `iters` spherical K-means iterations on GPU over `rows` (`[n, 2048]` unit-norm BF16),
/// returning per-row cluster assignment `0..k`.
#[expect(
    clippy::too_many_arguments,
    reason = "reuses preallocated GPU scratch buffers across recursive spherical splits"
)]
fn gpu_spherical_kmeans(
    stream: &Arc<CudaStream>,
    linear: &DenseLinear,
    ops: &Qwen4Ops,
    rows: &CudaSlice<bf16>,
    n: usize,
    k: usize,
    iters: usize,
    rng: &mut SplitMix64,
    centroids_bf16: &mut CudaSlice<bf16>,
    centroids_f32: &mut CudaSlice<f32>,
    counts: &mut CudaSlice<u32>,
    scores: &mut CudaSlice<bf16>,
    assign_dev: &mut CudaSlice<u32>,
    seed_dev: &mut CudaSlice<u32>,
) -> anyhow::Result<Vec<u32>> {
    const CHUNK: usize = 32_768;
    // Seed `k` distinct rows deterministically on GPU.
    let mut seed_ids = Vec::with_capacity(k);
    for _ in 0..k {
        let mut pick = rng.next_usize(n);
        for _ in 0..8 {
            if !seed_ids.contains(&(pick as u32)) {
                break;
            }
            pick = (pick + 1) % n;
        }
        seed_ids.push(u32::try_from(pick)?);
    }
    stream.memcpy_htod(&seed_ids, &mut seed_dev.slice_mut(..k))?;
    ops.gather_bf16_rows(
        stream,
        rows,
        &seed_dev.slice(..k),
        &mut centroids_bf16.slice_mut(..k * 2048),
        k,
    )?;

    for it in 0..iters {
        // Assign every row to its highest-cosine centroid in `CHUNK`-row tiles.
        let mut s = 0usize;
        while s < n {
            let cnt = (n - s).min(CHUNK);
            let x_v = rows.slice(s * 2048..(s + cnt) * 2048);
            let c_v = centroids_bf16.slice(..k * 2048);
            let mut sc_v = scores.slice_mut(..cnt * k);
            linear.gemm_bf16(stream, &mut [Bf16Proj::new(&c_v, &x_v, &mut sc_v)], cnt)?;
            ops.argmax_bf16_rows(
                stream,
                &scores.slice(..cnt * k),
                &mut assign_dev.slice_mut(s..s + cnt),
                cnt,
                k,
            )?;
            s += cnt;
        }
        if it + 1 < iters {
            ops.flashhead_update_centroids(
                stream,
                &rows.slice(..n * 2048),
                &assign_dev.slice(..n),
                &mut centroids_f32.slice_mut(..k * 2048),
                &mut counts.slice_mut(..k),
                &mut centroids_bf16.slice_mut(..k * 2048),
                n,
                k,
            )?;
        }
    }

    let mut host_assign = vec![0u32; n];
    stream.memcpy_dtoh(&assign_dev.slice(..n), &mut host_assign)?;
    stream.synchronize()?;
    Ok(host_assign)
}

#[expect(
    clippy::too_many_lines,
    reason = "runs coarse split, recursive refinement, tile packing, and final GPU centroid pass"
)]
fn build_index_on_gpu(
    stream: &Arc<CudaStream>,
    linear: &DenseLinear,
    ops: &Qwen4Ops,
    nvfp4_w: &CudaSlice<u8>,
    nvfp4_s: &CudaSlice<u8>,
    nvfp4_s2: &CudaSlice<f32>,
    vocab: usize,
) -> anyhow::Result<CachedIndex> {
    let mut w_unit = stream.alloc_zeros::<bf16>(vocab * 2048)?;
    ops.dequant_nvfp4_unit_rows(stream, nvfp4_w, nvfp4_s, nvfp4_s2, &mut w_unit, vocab)?;

    let mut rng = SplitMix64::new(0x51a5_4ead_0000_0042);
    let max_k = 64usize;
    let mut centroids_bf16 = stream.alloc_zeros::<bf16>(MAX_CLUSTERS * 2048)?;
    let mut centroids_f32 = stream.alloc_zeros::<f32>(MAX_CLUSTERS * 2048)?;
    let mut counts = stream.alloc_zeros::<u32>(MAX_CLUSTERS)?;
    let mut scores = stream.alloc_zeros::<bf16>(32_768 * max_k)?;
    let mut assign_dev = stream.alloc_zeros::<u32>(vocab)?;
    let mut seed_dev = stream.alloc_zeros::<u32>(max_k)?;

    // Stage 1: coarse 64-way spherical split across the full vocabulary.
    let coarse = gpu_spherical_kmeans(
        stream,
        linear,
        ops,
        &w_unit,
        vocab,
        64,
        8,
        &mut rng,
        &mut centroids_bf16,
        &mut centroids_f32,
        &mut counts,
        &mut scores,
        &mut assign_dev,
        &mut seed_dev,
    )?;

    let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); 64];
    for (tok, &c) in coarse.iter().enumerate() {
        buckets[(c as usize).min(63)].push(u32::try_from(tok)?);
    }

    let mut queue: VecDeque<Vec<u32>> = buckets.into_iter().filter(|b| !b.is_empty()).collect();
    let mut leaves: Vec<Vec<u32>> = Vec::with_capacity(1_500);

    // Reusable scratch for gathered sub-clusters.
    let max_sub = queue.iter().map(Vec::len).max().unwrap_or(1).max(1);
    let mut sub_rows = stream.alloc_zeros::<bf16>(max_sub * 2048)?;
    let mut sub_ids_dev = stream.alloc_zeros::<u32>(max_sub)?;

    // Stage 2: recursively split oversized clusters until `len <= MAX_CLUSTER_SIZE` (or budget cap).
    while let Some(members) = queue.pop_front() {
        let n = members.len();
        let total_planned = leaves.len() + queue.len() + 1;
        if n <= MAX_CLUSTER_SIZE || total_planned + 8 >= MAX_CLUSTERS {
            leaves.push(members);
            continue;
        }
        let k = if n > 2_048 {
            8usize
        } else if n > 1_024 {
            4usize
        } else {
            2usize
        }
        .min(MAX_CLUSTERS.saturating_sub(total_planned).max(1));
        if k <= 1 {
            leaves.push(members);
            continue;
        }

        // `linear.gemm_bf16` supports `n = 2, 4, 8` cleanly on both Blackwell and Ada.
        stream.memcpy_htod(&members, &mut sub_ids_dev.slice_mut(..n))?;
        ops.gather_bf16_rows(
            stream,
            &w_unit,
            &sub_ids_dev.slice(..n),
            &mut sub_rows.slice_mut(..n * 2048),
            n,
        )?;
        let sub_assign = gpu_spherical_kmeans(
            stream,
            linear,
            ops,
            &sub_rows,
            n,
            k,
            6,
            &mut rng,
            &mut centroids_bf16,
            &mut centroids_f32,
            &mut counts,
            &mut scores,
            &mut assign_dev,
            &mut seed_dev,
        )?;
        let mut parts: Vec<Vec<u32>> = vec![Vec::new(); k];
        for (&tok, &c) in members.iter().zip(&sub_assign) {
            parts[(c as usize).min(k - 1)].push(tok);
        }
        parts.retain(|p| !p.is_empty());
        if parts.len() <= 1 {
            let mid = n / 2;
            queue.push_back(members[..mid].to_vec());
            queue.push_back(members[mid..].to_vec());
        } else {
            for p in parts {
                queue.push_back(p);
            }
        }
    }

    let num_clusters = leaves.len();
    if num_clusters == 0 || num_clusters > MAX_CLUSTERS {
        bail!("invalid FlashHead cluster count {num_clusters}");
    }

    // Build final `assign[vocab]` and tile-padded `vocab_id_perm`.
    let mut final_assign = vec![0u32; vocab];
    let mut cluster_tile_start = Vec::with_capacity(num_clusters);
    let mut cluster_tile_count = Vec::with_capacity(num_clusters);
    let mut vocab_id_perm = Vec::with_capacity(vocab + num_clusters * 16);
    let mut cur_tile = 0usize;
    for (cid, members) in leaves.iter().enumerate() {
        let cid_u32 = u32::try_from(cid)?;
        let tiles = members.len().div_ceil(16);
        cluster_tile_start.push(i32::try_from(cur_tile)?);
        cluster_tile_count.push(i32::try_from(tiles)?);
        cur_tile += tiles;
        for &tok in members {
            final_assign[tok as usize] = cid_u32;
            vocab_id_perm.push(i32::try_from(tok)?);
        }
        let pad = tiles * 16 - members.len();
        vocab_id_perm.extend(std::iter::repeat_n(-1i32, pad));
    }

    // Compute exact unit-normalized centroids for all `num_clusters` leaves in one GPU pass.
    stream.memcpy_htod(&final_assign, &mut assign_dev)?;
    ops.flashhead_update_centroids(
        stream,
        &w_unit,
        &assign_dev,
        &mut centroids_f32.slice_mut(..num_clusters * 2048),
        &mut counts.slice_mut(..num_clusters),
        &mut centroids_bf16.slice_mut(..num_clusters * 2048),
        vocab,
        num_clusters,
    )?;

    let mut host_centroids = vec![bf16::ZERO; num_clusters * 2048];
    stream.memcpy_dtoh(
        &centroids_bf16.slice(..num_clusters * 2048),
        &mut host_centroids,
    )?;
    stream.synchronize()?;

    Ok(CachedIndex {
        num_clusters,
        centroids_bf16: host_centroids,
        cluster_tile_start,
        cluster_tile_count,
        vocab_id_perm,
    })
}

impl MtpFlashHead {
    /// Builds (or loads from `/tmp` cache) a FlashHead semantic cluster index for the NVFP4
    /// `lm_head` (`[vocab, 2048]`). Returns `Ok(None)` when disabled (`SIPHON_FLASHHEAD_TILES=0`)
    /// or for small vocabularies (`<= 65,536`).
    pub(crate) fn build_or_load(
        stream: &Arc<CudaStream>,
        linear: &DenseLinear,
        ops: &Qwen4Ops,
        nvfp4_w: &CudaSlice<u8>,
        nvfp4_s: &CudaSlice<u8>,
        nvfp4_s2: &CudaSlice<f32>,
        vocab: usize,
    ) -> anyhow::Result<Option<Self>> {
        let budget_tiles = flashhead_budget_tiles(vocab);
        if budget_tiles == 0 {
            return Ok(None);
        }

        // Fingerprint the NVFP4 `lm_head` weights deterministically (first + last 4 KiB).
        let sample_len = 4096usize.min(nvfp4_w.len());
        let mut head_bytes = vec![0u8; sample_len];
        let mut tail_bytes = vec![0u8; sample_len];
        stream.memcpy_dtoh(&nvfp4_w.slice(..sample_len), &mut head_bytes)?;
        stream.memcpy_dtoh(
            &nvfp4_w.slice(nvfp4_w.len() - sample_len..),
            &mut tail_bytes,
        )?;
        stream.synchronize()?;
        let fp = fnv1a_64(&tail_bytes, fnv1a_64(&head_bytes, 0xcbf2_9ce4_8422_2325));
        let path = cache_path(vocab, fp);

        let idx = if let Some(cached) = load_cache(&path, vocab)? {
            cached
        } else {
            let built = build_index_on_gpu(stream, linear, ops, nvfp4_w, nvfp4_s, nvfp4_s2, vocab)?;
            let _ = save_cache(&path, vocab, &built);
            built
        };

        // Upload centroids and quantize to per-row FP8 (~2.3 MiB, 100% L2-resident).
        let c_bf16 = stream.clone_htod(&idx.centroids_bf16)?;
        let mut centroids_q = stream.alloc_zeros::<u8>(idx.num_clusters * 2048)?;
        let mut centroids_s = stream.alloc_zeros::<f32>(idx.num_clusters)?;
        ops.quantize_fp8_rows(
            stream,
            &c_bf16,
            &mut centroids_q,
            &mut centroids_s,
            idx.num_clusters,
            2048,
        )?;
        let cluster_tile_start = stream.clone_htod(&idx.cluster_tile_start)?;
        let cluster_tile_count = stream.clone_htod(&idx.cluster_tile_count)?;
        let vocab_id_perm = stream.clone_htod(&idx.vocab_id_perm)?;
        let centroid_scores = stream.alloc_zeros::<bf16>(idx.num_clusters)?;
        let active_tiles = stream.alloc_zeros::<i32>(budget_tiles)?;
        let cand_ids_scratch = stream.alloc_zeros::<i32>(budget_tiles * 16)?;
        stream.synchronize()?;

        Ok(Some(Self {
            centroids_q,
            centroids_s,
            cluster_tile_start,
            cluster_tile_count,
            vocab_id_perm,
            centroid_scores,
            active_tiles,
            cand_ids_scratch,
            num_clusters: idx.num_clusters,
            budget_tiles,
        }))
    }
}
