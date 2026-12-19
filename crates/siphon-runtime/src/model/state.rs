//! Per-visit cache state, snapshots, trace buffers, and host-RAM save/restore for [`Model`].

use anyhow::ensure;
use cudarc::driver::CudaSlice;
use half::bf16;

use super::{Model, map_visits};
use crate::{
    nvfp4_host::{E2M1_LUT, fp8_e4m3_to_f32},
    ops::attention::{self, KvCache, KvData},
};

/// The caches one layer visit keeps across tokens.
#[derive(Debug)]
pub(super) struct VisitState {
    pub(super) kv: KvCache,
    /// Short-conv input history, F32 `[kernel - 1, dims]`: keys, values, post-attention
    /// and post-MLP, as in MLX-LM's `ArraysCache(4)`.
    pub(super) conv: [CudaSlice<f32>; 4],
}

/// One visit's caches from [`Model::cache_snapshot`].
#[derive(Debug)]
pub struct VisitSnapshot {
    /// Keys in cache-slot order, shaped `[slots, key_value_heads, head_dim]`.
    pub keys: Vec<f32>,
    /// Values in the same shape and order as [`Self::keys`].
    pub values: Vec<f32>,
    /// Key, value, post-attention, and post-MLP convolution histories.
    pub conv: Vec<Vec<f32>>,
}

pub(super) fn widen(x: &[bf16]) -> Vec<f32> {
    x.iter().map(|v| v.to_f32()).collect()
}

/// The values of NVFP4 cache slots (`[slots, FP4_ROW]` bytes), as `[slots, 8, 128]`.
fn fp4_to_f32(bytes: &[u8]) -> Vec<f32> {
    fp4_to_f32_grouped::<{ attention::FP4_ROW }, 16>(bytes)
}

/// The values of group-32 NVFP4 cache slots (`[slots, FP4_G32_ROW]` bytes), as `[slots, 8, 128]`.
fn fp4_g32_to_f32(bytes: &[u8]) -> Vec<f32> {
    fp4_to_f32_grouped::<{ attention::FP4_G32_ROW }, 32>(bytes)
}

fn fp4_to_f32_grouped<const ROW: usize, const GROUP: usize>(bytes: &[u8]) -> Vec<f32> {
    let heads = attention::KV_HEADS;
    let dims = attention::HEAD_DIM;
    let mut out = Vec::with_capacity(bytes.len() / ROW * heads * dims);
    for slot in bytes.as_chunks::<ROW>().0 {
        let (data, scales) = slot.split_at(heads * dims / 2);
        for i in 0..heads * dims {
            let nibble = (data[i / 2] >> (4 * (i % 2))) & 0xf;
            out.push(E2M1_LUT[usize::from(nibble)] * fp8_e4m3_to_f32(scales[i / GROUP]));
        }
    }
    out
}

/// Host-resident snapshot of one visit's KV cache from [`Model::save_state`].
#[derive(Debug)]
enum SavedKvData {
    Bf16 { keys: Vec<bf16>, values: Vec<bf16> },
    Fp8 { keys: Vec<u8>, values: Vec<u8> },
    Nvfp4 { keys: Vec<u8>, values: Vec<u8> },
    Nvfp4G32 { keys: Vec<u8>, values: Vec<u8> },
}

/// A host copy of everything a sequence keeps across tokens, from [`Model::save_state`]:
/// the filled slots of every global KV cache, every sliding ring, every conv state and the
/// position. Kept in host RAM so startup width-pricing never takes GPU VRAM or fragments
/// the CUDA memory pool.
#[derive(Debug)]
pub struct SavedState {
    visits: Vec<(SavedKvData, Vec<Vec<f32>>)>,
    position: usize,
}

/// Inputs and outputs of each visit, read back for parity checks.
#[derive(Debug, Default)]
pub struct Trace {
    /// The visits in execution order, including each pass through the repeated core.
    pub visits: Vec<VisitTrace>,
    /// F32 logits after the softcap, `[unpadded_vocab]`.
    pub logits: Vec<f32>,
}

/// Device intermediates copied to the host for one decoder-layer visit.
#[derive(Debug)]
pub struct VisitTrace {
    /// The BF16 hidden vector at the start of the visit.
    pub input: Vec<bf16>,
    /// The BF16 hidden vector after the visit.
    pub output: Vec<bf16>,
    /// The block states after the visit, F32 `[blocks, hidden]`.
    pub blocks: Vec<f32>,
}

impl Model {
    /// Copies every visit's KV cache and short-conv histories to the host for parity checks.
    ///
    /// The returned values are in physical cache order. Map the full range before
    /// reading a pooled slot this way.
    ///
    /// # Errors
    ///
    /// Returns an error if copying the buffers to the host fails.
    pub fn cache_snapshot(&self) -> anyhow::Result<Vec<VisitSnapshot>> {
        let stream = &self.ctx.stream;
        self.visits
            .iter()
            .map(|v| {
                let (keys, values) = match v.kv.data() {
                    KvData::Bf16 { keys, values } => (
                        widen(&stream.clone_dtoh(keys)?),
                        widen(&stream.clone_dtoh(values)?),
                    ),
                    KvData::Fp8 { keys, values } => (
                        stream
                            .clone_dtoh(keys)?
                            .into_iter()
                            .map(fp8_e4m3_to_f32)
                            .collect(),
                        stream
                            .clone_dtoh(values)?
                            .into_iter()
                            .map(fp8_e4m3_to_f32)
                            .collect(),
                    ),
                    KvData::Nvfp4 { keys, values } => (
                        fp4_to_f32(&stream.clone_dtoh(keys)?),
                        fp4_to_f32(&stream.clone_dtoh(values)?),
                    ),
                    KvData::Nvfp4G32 { keys, values } => (
                        fp4_g32_to_f32(&stream.clone_dtoh(keys)?),
                        fp4_g32_to_f32(&stream.clone_dtoh(values)?),
                    ),
                };
                Ok(VisitSnapshot {
                    keys,
                    values,
                    conv: v
                        .conv
                        .iter()
                        .map(|c| Ok(stream.clone_dtoh(c)?))
                        .collect::<anyhow::Result<_>>()?,
                })
            })
            .collect()
    }

    /// Copies the slots of every global KV cache below the position, every sliding ring,
    /// every conv state and the position on the device, so that [`Model::restore_state`]
    /// can return to them exactly. A global cache's slots from the position on are left
    /// out: no kernel reads a slot there before writing it, and copying the whole cache
    /// would double its memory at long capacities.
    ///
    /// # Errors
    ///
    /// Returns an error if CUDA cannot allocate or copy the snapshot buffers.
    pub fn save_state(&self) -> anyhow::Result<SavedState> {
        let stream = &self.ctx.stream;
        let visits = self
            .visits
            .iter()
            .map(|v| {
                // At least one slot, so that no copy is empty.
                let slots = if v.kv.window().is_some() {
                    v.kv.slots()
                } else {
                    self.position.clamp(1, v.kv.slots())
                };
                let kv = match v.kv.data() {
                    KvData::Bf16 { keys, values } => {
                        let len = keys.len() / v.kv.slots() * slots;
                        SavedKvData::Bf16 {
                            keys: stream.clone_dtoh(&keys.slice(..len))?,
                            values: stream.clone_dtoh(&values.slice(..len))?,
                        }
                    }
                    KvData::Fp8 { keys, values } => {
                        let len = keys.len() / v.kv.slots() * slots;
                        SavedKvData::Fp8 {
                            keys: stream.clone_dtoh(&keys.slice(..len))?,
                            values: stream.clone_dtoh(&values.slice(..len))?,
                        }
                    }
                    KvData::Nvfp4 { keys, values } => {
                        let len = keys.len() / v.kv.slots() * slots;
                        SavedKvData::Nvfp4 {
                            keys: stream.clone_dtoh(&keys.slice(..len))?,
                            values: stream.clone_dtoh(&values.slice(..len))?,
                        }
                    }
                    KvData::Nvfp4G32 { keys, values } => {
                        let len = keys.len() / v.kv.slots() * slots;
                        SavedKvData::Nvfp4G32 {
                            keys: stream.clone_dtoh(&keys.slice(..len))?,
                            values: stream.clone_dtoh(&values.slice(..len))?,
                        }
                    }
                };
                let conv = v
                    .conv
                    .iter()
                    .map(|c| stream.clone_dtoh(c))
                    .collect::<Result<_, _>>()?;
                Ok((kv, conv))
            })
            .collect::<anyhow::Result<_>>()?;
        Ok(SavedState {
            visits,
            position: self.position,
        })
    }

    /// Returns every KV cache, conv state and the position to `state`, which
    /// [`Model::save_state`] took from this model.
    ///
    /// # Errors
    ///
    /// Returns an error if the saved visit count, cache format, or buffer sizes are
    /// incompatible, or if CUDA cannot restore the buffers.
    pub fn restore_state(&mut self, state: &SavedState) -> anyhow::Result<()> {
        let stream = &self.ctx.stream;
        ensure!(
            state.visits.len() == self.visits.len(),
            "the state has {} visits, the model {}",
            state.visits.len(),
            self.visits.len()
        );
        map_visits(
            &mut self.visits,
            self.ring_slab.as_mut(),
            state.position.max(1),
            stream,
        )?;
        for (v, (kv, conv)) in self.visits.iter_mut().zip(&state.visits) {
            // A ring is saved whole, a global cache up to the saved position.
            let ring = v.kv.window().is_some();
            let fits = |saved: usize, cache: usize| saved == cache || (!ring && saved < cache);
            match (v.kv.data_mut(), kv) {
                (KvData::Bf16 { keys, values }, SavedKvData::Bf16 { keys: k, values: x }) => {
                    ensure!(fits(k.len(), keys.len()), "the cache sizes differ");
                    stream.memcpy_htod(k, &mut keys.slice_mut(..k.len()))?;
                    stream.memcpy_htod(x, &mut values.slice_mut(..x.len()))?;
                }
                (KvData::Fp8 { keys, values }, SavedKvData::Fp8 { keys: k, values: x })
                | (KvData::Nvfp4 { keys, values }, SavedKvData::Nvfp4 { keys: k, values: x })
                | (
                    KvData::Nvfp4G32 { keys, values },
                    SavedKvData::Nvfp4G32 { keys: k, values: x },
                ) => {
                    ensure!(fits(k.len(), keys.len()), "the cache sizes differ");
                    stream.memcpy_htod(k, &mut keys.slice_mut(..k.len()))?;
                    stream.memcpy_htod(x, &mut values.slice_mut(..x.len()))?;
                }
                _ => anyhow::bail!("the cache formats differ"),
            }
            for (dst, src) in v.conv.iter_mut().zip(conv) {
                stream.memcpy_htod(src, dst)?;
            }
        }
        self.position = state.position;
        self.sequence = self.new_sequence();
        Ok(())
    }
}
