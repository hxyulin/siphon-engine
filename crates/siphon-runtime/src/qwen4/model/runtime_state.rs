//! Qwen 4 batch, verify, MTP, and scratch runtime buffer containers.

use super::*;

/// Classification of a prefix-snapshot state region for live-slot zero-copy restore.
/// Append-only KV regions (`FullKv`, `MtpKv`) are skipped on restore when the target slot
/// already holds the exact prefix in its mapped KV buffers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PrefixRegionKind {
    Mutable,
    FullKv,
    MtpKv,
}

/// Independent sequence state for batched decode slots `1..max_batch` (slot `0` lives directly
/// on [`Qwen4Model`] so single-stream decode incurs zero indirection or extra VRAM).
pub(super) struct ExtraSlotState {
    pub(super) layers: Vec<LayerState>,
    pub(super) ple_states: Vec<Option<PleState>>,
    pub(super) ple_hist_host: [i64; 2],
    pub(super) pos: usize,
    pub(super) rope_delta: i32,
    pub(super) slot_active: bool,
    pub(super) live_kv_key: Vec<u32>,
    pub(super) live_kv_rope_delta: i32,
    pub(super) live_kv_mtp_pos: usize,
}

impl ExtraSlotState {
    #[expect(
        clippy::too_many_arguments,
        reason = "allocates per-slot GDN, QSA KV, indexer, and PLE state from runtime mode flags"
    )]
    pub(super) fn alloc(
        stream: &Arc<CudaStream>,
        cfg: &Qwen4Config,
        weights: &Qwen4Weights,
        capacity: usize,
        kv_mode: Qwen4KvMode,
        gdn_state_mode: Qwen4GdnStateMode,
        indexer_mode: Qwen4IndexerMode,
        pools: Option<&Qwen4KvPools>,
    ) -> anyhow::Result<Self> {
        let conv_dim = cfg.linear_conv_dim();
        let nv = cfg.linear_num_value_heads;
        let hc_h = cfg.hc_hidden_size();
        let eos = i64::from(cfg.primary_eos_id());

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let mut ple_states = Vec::with_capacity(cfg.num_hidden_layers);
        for lw in &weights.layers {
            let state = match &lw.attn {
                Qwen4AttnWeights::Linear(_) => LayerState::Linear(GdnState {
                    conv: stream.alloc_zeros::<bf16>(3 * conv_dim)?,
                    recurrent: GdnRecurrentBuf::alloc(stream, nv * 128 * 128, gdn_state_mode)?,
                }),
                Qwen4AttnWeights::Full(_) => LayerState::Full(QsaState::alloc(
                    stream,
                    capacity,
                    cfg,
                    kv_mode,
                    indexer_mode,
                    pools,
                )?),
            };
            layers.push(state);
            let ple = if lw.ple.is_some() {
                Some(PleState {
                    token_hist: stream.clone_htod(&[eos, eos])?,
                    conv: stream.alloc_zeros::<bf16>(9 * hc_h)?,
                })
            } else {
                None
            };
            ple_states.push(ple);
        }
        Ok(Self {
            layers,
            ple_states,
            ple_hist_host: [eos, eos],
            pos: 0,
            rope_delta: 0,
            slot_active: false,
            live_kv_key: Vec::new(),
            live_kv_rope_delta: 0,
            live_kv_mtp_pos: 0,
        })
    }
}

pub(super) enum QsaKvBatchPtrs {
    Bf16 {
        k_ptrs: CudaSlice<u64>,
        v_ptrs: CudaSlice<u64>,
    },
    Quant {
        k_q_ptrs: CudaSlice<u64>,
        k_s_ptrs: CudaSlice<u64>,
        v_q_ptrs: CudaSlice<u64>,
        v_s_ptrs: CudaSlice<u64>,
        nvfp4: bool,
    },
}

pub(super) struct QsaBatchPtrs {
    pub(super) kv: QsaKvBatchPtrs,
    pub(super) idx_tail_ptrs: CudaSlice<u64>,
    pub(super) k_comp_ptrs: CudaSlice<u64>,
}

#[expect(
    clippy::large_enum_variant,
    reason = "only 40 layer entries exist for the lifetime of the batch runtime"
)]
pub(super) enum LayerBatchPtrs {
    Linear {
        conv_ptrs: CudaSlice<u64>,
        rec_ptrs: CudaSlice<u64>,
    },
    Full(QsaBatchPtrs),
}

pub(super) struct BatchPtrTables {
    pub(super) layers: Vec<LayerBatchPtrs>,
    pub(super) ple_hist: Vec<Option<CudaSlice<u64>>>,
    pub(super) ple_conv: Vec<Option<CudaSlice<u64>>>,
}

/// Per-slot bundled MTP state for batched speculative decoding (`slots 1..max_batch`).
pub(super) struct ExtraMtpSlot {
    pub(super) state: QsaState,
    pub(super) idx_tail_post0: CudaSlice<bf16>,
    pub(super) last_target_hyper: CudaSlice<bf16>,
    pub(super) pos: usize,
    pub(super) prompt_lookup: PromptLookup,
}

/// Multi-slot batched speculative verification + batched MTP drafting runtime.
pub(super) struct BatchSpecRuntime {
    pub(super) max_draft: usize,
    pub(super) max_verify_rows: usize,
    pub(super) extra_mtp: Vec<ExtraMtpSlot>,
    pub(super) mtp_qsa_ptrs: QsaBatchPtrs,
    pub(super) mtp_last_hyper_ptrs: CudaSlice<u64>,
    pub(super) mtp_idx_tail_ptrs: CudaSlice<u64>,
    pub(super) mtp_idx_tail_post0_ptrs: CudaSlice<u64>,
    pub(super) commit_stream: Arc<CudaStream>,
    pub(super) commit_done: CudaEvent,
    pub(super) commit_pending: bool,
    pub(super) commit_slot_ids_dev: CudaSlice<i32>,
    pub(super) commit_base_pos_dev: CudaSlice<i32>,
    pub(super) commit_token_ids_dev: CudaSlice<u32>,
    pub(super) gdn_raw_qkv_hist: Vec<CudaSlice<bf16>>,
    pub(super) gdn_rec_k: Vec<CudaSlice<f32>>,
    pub(super) gdn_rec_v: Vec<CudaSlice<f32>>,
    pub(super) gdn_rec_db: Vec<CudaSlice<f32>>,
    pub(super) gdn_commit_ptrs: CudaSlice<u64>,
    pub(super) qsa_idx_k_hist: Vec<CudaSlice<bf16>>,
    pub(super) qsa_commit_ptrs: CudaSlice<u64>,
    pub(super) ple_x_hist: Option<CudaSlice<bf16>>,
    pub(super) row_slot_ids_dev: CudaSlice<i32>,
    pub(super) row_positions_dev: CudaSlice<i32>,
    pub(super) row_rope_deltas_dev: CudaSlice<i32>,
    pub(super) row_src_dev: CudaSlice<i32>,
    pub(super) keep_dev: CudaSlice<i32>,
    pub(super) row_starts_dev: CudaSlice<i32>,
    pub(super) row_counts_dev: CudaSlice<i32>,
    pub(super) root_tokens_dev: CudaSlice<u32>,
    pub(super) draft_tokens_dev: CudaSlice<u32>,
    pub(super) draft_tokens_host: PinnedBuf<u32>,
    pub(super) verify_preds_dev: CudaSlice<u32>,
    pub(super) verify_preds_host: PinnedBuf<u32>,
    pub(super) verify_sample_out: CudaSlice<i32>,
    pub(super) verify_sample_host: PinnedBuf<i32>,
    pub(super) verify_logits: Option<CudaSlice<bf16>>,
    pub(super) verify_hyper: CudaSlice<bf16>,
    pub(super) mtp_hyper_out: CudaSlice<bf16>,
    pub(super) mtp_preds_dev: CudaSlice<u32>,
    pub(super) mtp_preds_host: PinnedBuf<u32>,
    pub(super) mtp_sample_out: CudaSlice<i32>,
    pub(super) mtp_sample_host: PinnedBuf<i32>,
    pub(super) mtp_logits: Option<CudaSlice<bf16>>,
    pub(super) verify_graphs: GraphCache<(usize, usize, bool, bool)>,
    pub(super) mtp_step_graphs: GraphCache<(usize, bool, bool)>,
}

/// Multi-slot batched decode runtime (`1..=MAX_QWEN4_BATCH` concurrent sequences) with static
/// per-layer device pointer tables and CUDA graphs keyed on `(batch, any_sparse, fused_argmax)`.
pub(super) struct BatchRuntime {
    pub(super) max_batch: usize,
    pub(super) extra_slots: Vec<ExtraSlotState>,
    pub(super) slot_ids_dev: CudaSlice<i32>,
    pub(super) positions_dev: CudaSlice<i32>,
    pub(super) rope_deltas_dev: CudaSlice<i32>,
    pub(super) next_tokens_dev: CudaSlice<u32>,
    pub(super) batch_logits: Option<CudaSlice<bf16>>,
    pub(super) batch_sample_out: CudaSlice<i32>,
    pub(super) layer_ptrs: Vec<LayerBatchPtrs>,
    pub(super) ple_hist_ptrs: Vec<Option<CudaSlice<u64>>>,
    pub(super) ple_conv_ptrs: Vec<Option<CudaSlice<u64>>>,
    pub(super) graphs: GraphCache<(usize, bool, bool)>,
    pub(super) spec: Option<BatchSpecRuntime>,
}

impl BatchRuntime {
    #[expect(
        clippy::too_many_lines,
        reason = "builds static per-layer GDN, QSA, and PLE device pointer tables in one pass"
    )]
    pub(super) fn build_ptr_tables(
        stream: &Arc<CudaStream>,
        slot0_layers: &[LayerState],
        slot0_ple: &[Option<PleState>],
        extra_slots: &[ExtraSlotState],
    ) -> anyhow::Result<BatchPtrTables> {
        let max_batch = 1 + extra_slots.len();
        let num_layers = slot0_layers.len();
        let mut layer_ptrs = Vec::with_capacity(num_layers);
        let mut ple_hist_ptrs = Vec::with_capacity(num_layers);
        let mut ple_conv_ptrs = Vec::with_capacity(num_layers);

        for l in 0..num_layers {
            let entry = match &slot0_layers[l] {
                LayerState::Linear(_) => {
                    let mut convs = Vec::with_capacity(max_batch);
                    let mut recs = Vec::with_capacity(max_batch);
                    for s in 0..max_batch {
                        let st = if s == 0 {
                            &slot0_layers[l]
                        } else {
                            &extra_slots[s - 1].layers[l]
                        };
                        let LayerState::Linear(g) = st else {
                            unreachable!("layer types match across slots");
                        };
                        convs.push(g.conv.device_ptr(stream).0);
                        recs.push(g.recurrent.device_ptr(stream));
                    }
                    LayerBatchPtrs::Linear {
                        conv_ptrs: stream.clone_htod(&convs)?,
                        rec_ptrs: stream.clone_htod(&recs)?,
                    }
                }
                LayerState::Full(q0) => {
                    let is_bf16 = matches!(q0.kv, QsaKvCache::Bf16 { .. });
                    let is_nvfp4 = matches!(q0.kv, QsaKvCache::Nvfp4Host { .. });
                    let mut tails = Vec::with_capacity(max_batch);
                    let mut kcomps = Vec::with_capacity(max_batch);
                    let mut k_or_kq = Vec::with_capacity(max_batch);
                    let mut v_or_ks = Vec::with_capacity(max_batch);
                    let mut v_quant_ptrs = Vec::with_capacity(max_batch);
                    let mut v_scale_ptrs = Vec::with_capacity(max_batch);
                    for s in 0..max_batch {
                        let st = if s == 0 {
                            &slot0_layers[l]
                        } else {
                            &extra_slots[s - 1].layers[l]
                        };
                        let LayerState::Full(q) = st else {
                            unreachable!("layer types match across slots");
                        };
                        tails.push(q.idx_tail.device_ptr(stream).0);
                        kcomps.push(q.k_comp_cache.device_ptr_u64(stream));
                        match &q.kv {
                            QsaKvCache::Bf16 { k, v } => {
                                k_or_kq.push(k.device_ptr(stream).0);
                                v_or_ks.push(v.device_ptr(stream).0);
                            }
                            QsaKvCache::Fp8Gpu { k_q, k_s, v_q, v_s }
                            | QsaKvCache::Fp8Host { k_q, k_s, v_q, v_s }
                            | QsaKvCache::Nvfp4Host { k_q, k_s, v_q, v_s } => {
                                k_or_kq.push(k_q.device_ptr(stream).0);
                                v_or_ks.push(k_s.device_ptr(stream).0);
                                v_quant_ptrs.push(v_q.device_ptr(stream).0);
                                v_scale_ptrs.push(v_s.device_ptr(stream).0);
                            }
                        }
                    }
                    let kv = if is_bf16 {
                        QsaKvBatchPtrs::Bf16 {
                            k_ptrs: stream.clone_htod(&k_or_kq)?,
                            v_ptrs: stream.clone_htod(&v_or_ks)?,
                        }
                    } else {
                        QsaKvBatchPtrs::Quant {
                            k_q_ptrs: stream.clone_htod(&k_or_kq)?,
                            k_s_ptrs: stream.clone_htod(&v_or_ks)?,
                            v_q_ptrs: stream.clone_htod(&v_quant_ptrs)?,
                            v_s_ptrs: stream.clone_htod(&v_scale_ptrs)?,
                            nvfp4: is_nvfp4,
                        }
                    };
                    LayerBatchPtrs::Full(QsaBatchPtrs {
                        kv,
                        idx_tail_ptrs: stream.clone_htod(&tails)?,
                        k_comp_ptrs: stream.clone_htod(&kcomps)?,
                    })
                }
            };
            layer_ptrs.push(entry);

            if slot0_ple[l].is_some() {
                let mut hists = Vec::with_capacity(max_batch);
                let mut convs = Vec::with_capacity(max_batch);
                for s in 0..max_batch {
                    let ple = if s == 0 {
                        slot0_ple[l].as_ref()
                    } else {
                        extra_slots[s - 1].ple_states[l].as_ref()
                    };
                    let p = ple.expect("PLE layer present across all slots");
                    hists.push(p.token_hist.device_ptr(stream).0);
                    convs.push(p.conv.device_ptr(stream).0);
                }
                ple_hist_ptrs.push(Some(stream.clone_htod(&hists)?));
                ple_conv_ptrs.push(Some(stream.clone_htod(&convs)?));
            } else {
                ple_hist_ptrs.push(None);
                ple_conv_ptrs.push(None);
            }
        }
        Ok(BatchPtrTables {
            layers: layer_ptrs,
            ple_hist: ple_hist_ptrs,
            ple_conv: ple_conv_ptrs,
        })
    }
}

/// Shared speculative-verify rollback snapshots, verify logits/predictions, and captured
/// target verify CUDA graphs (used by both bundled MTP and external DFlash 2 drafters).
pub(super) struct VerifyRuntime {
    /// Per-layer GDN conv rollback snapshots (`[MAX_QWEN4_VERIFY, 3, conv_dim]`).
    pub(super) gdn_conv_hist: Vec<CudaSlice<bf16>>,
    /// Per-layer recorded normalized GDN keys (`[MAX_QWEN4_VERIFY, nk * 128]`).
    pub(super) gdn_rec_k: Vec<CudaSlice<f32>>,
    /// Per-layer recorded GDN values (`[MAX_QWEN4_VERIFY, nv * 128]`).
    pub(super) gdn_rec_v: Vec<CudaSlice<f32>>,
    /// Per-layer recorded GDN `(decay, beta)` pairs (`[MAX_QWEN4_VERIFY, nv * 2]`).
    pub(super) gdn_rec_db: Vec<CudaSlice<f32>>,
    /// PLE dilated conv rollback snapshots (`[MAX_QWEN4_VERIFY, 9, hc_h]`).
    pub(super) ple_conv_hist: Option<CudaSlice<bf16>>,
    /// Per-layer QSA `idx_tail` rollback snapshots (`[MAX_QWEN4_VERIFY, 4, idx_head_dim]`).
    pub(super) qsa_idx_tail_hist: Vec<CudaSlice<bf16>>,
    /// Per-layer QSA compressed group key staging for 1-leaf tree verify (`[idx_head_dim]`).
    pub(super) qsa_leaf_k_comp: Vec<CudaSlice<bf16>>,
    /// Device parent row index (`0..=w-2`, where `w-2` = linear chain) for 1-leaf 2-branch tree verify.
    pub(super) branch_parent_dev: CudaSlice<i32>,
    /// Whether confidence-gated 1-leaf 2-branch tree verification is enabled (`SIPHON_MTP_TREE=0` disables).
    pub(super) tree_enabled: bool,
    /// Cumulative `(branched_rounds, leaf_wins)` counters for the current sequence.
    pub(super) tree_branched_rounds: usize,
    pub(super) tree_leaf_wins: usize,
    /// Verify logits for all `W` rows (`[MAX_QWEN4_VERIFY, vocab_size]`).
    pub(super) verify_logits: CudaSlice<bf16>,
    /// Verify greedy argmax predictions (`[MAX_QWEN4_VERIFY]`).
    pub(super) verify_preds: CudaSlice<u32>,
    /// Verify sampled predictions (`[MAX_QWEN4_VERIFY]`).
    pub(super) verify_sample_out: CudaSlice<i32>,
    /// Pinned host bounce buffer for async `verify_preds` D2H readback.
    pub(super) verify_preds_host: PinnedBuf<u32>,
    /// Pinned host bounce buffer for async `verify_sample_out` D2H readback.
    pub(super) verify_sample_host: PinnedBuf<i32>,
    /// Captured CUDA graphs for `W`-token target verify passes, keyed on `(w, sparse, fused_argmax)`.
    pub(super) verify_graphs: GraphCache<(usize, bool, bool)>,
    /// Captured CUDA graphs for post-verify state commits, keyed on `(slot, on_aux_stream)`.
    pub(super) commit_graphs: GraphCache<(usize, bool)>,
    /// Single device-slot post-verify commit graph (keyed on `on_aux_stream`), reading
    /// `slot_dev[0]` written by `qwen4_spec_accept` so commit runs with zero host round-trip.
    pub(super) commit_devslot_graphs: GraphCache<bool>,
    /// Pre-uploaded device pointer table (`6 * num_gdn_layers` u64s) for single-launch batched GDN commit.
    pub(super) gdn_commit_ptrs: Option<CudaSlice<u64>>,
    /// Pre-uploaded device pointer table (`2 * num_qsa_layers` u64s) for single-launch batched QSA commit.
    pub(super) qsa_commit_ptrs: Option<CudaSlice<u64>>,
    /// Pre-uploaded device pointer table (`3 * num_ple_layers` u64s) for single-launch batched PLE commit.
    pub(super) ple_commit_ptrs: Option<CudaSlice<u64>>,
    /// Number of PLE layers represented in `ple_commit_ptrs`.
    pub(super) num_ple_layers: usize,
    /// Device scalar (`i32[1]`) holding accepted slot (`0..=7`) written by `qwen4_spec_accept`.
    pub(super) slot_dev: CudaSlice<i32>,
    /// Device PLE token history (`i64[2]`) updated by `qwen4_spec_accept`.
    pub(super) ple_hist_dev: CudaSlice<i64>,
    /// Packed GPU-accept output (`[accepted, keep, emitted[0..8], last_conf_bits]`, 11 u32s = 44 B).
    pub(super) accept_out_dev: CudaSlice<u32>,
    /// Pinned host bounce buffer for single-transfer 44-byte `accept_out_dev` D2H readback.
    pub(super) accept_out_host: PinnedBuf<u32>,
    /// Dedicated event signaling completion of async `aux_stream` target-state commit.
    pub(super) commit_done_event: CudaEvent,
    /// `true` while an overlapped `aux_stream` target-state commit is in flight.
    pub(super) aux_commit_pending: bool,
    /// GPU timing events (zero extra syncs) for exact hardware Phase C / draft / verify timing.
    pub(super) ev_phc_start: CudaEvent,
    pub(super) ev_phc_end: CudaEvent,
    pub(super) ev_draft_end: CudaEvent,
    pub(super) ev_verify_end: CudaEvent,
    /// `true` when `ev_phc_start..ev_phc_end` holds a clean (non-capture) previous Phase C measurement.
    pub(super) ev_phc_valid: bool,
}

impl VerifyRuntime {
    pub(super) fn new(stream: &Arc<CudaStream>, cfg: &Qwen4Config) -> anyhow::Result<Self> {
        let hc_h = cfg.hc_hidden_size();
        let conv_dim = cfg.linear_conv_dim();
        let nk = cfg.linear_num_key_heads;
        let nv = cfg.linear_num_value_heads;
        let has_ple = (0..cfg.num_hidden_layers).any(|l| cfg.has_ple(l));

        let mut gdn_conv_hist = Vec::new();
        let mut gdn_rec_k = Vec::new();
        let mut gdn_rec_v = Vec::new();
        let mut gdn_rec_db = Vec::new();
        let mut qsa_idx_tail_hist = Vec::new();
        let mut qsa_leaf_k_comp = Vec::new();
        for lt in &cfg.layer_types {
            match lt {
                siphon::Qwen4LayerType::LinearAttention => {
                    gdn_conv_hist
                        .push(stream.alloc_zeros::<bf16>(MAX_QWEN4_VERIFY * 3 * conv_dim)?);
                    gdn_rec_k.push(stream.alloc_zeros::<f32>(MAX_QWEN4_VERIFY * nk * 128)?);
                    gdn_rec_v.push(stream.alloc_zeros::<f32>(MAX_QWEN4_VERIFY * nv * 128)?);
                    gdn_rec_db.push(stream.alloc_zeros::<f32>(MAX_QWEN4_VERIFY * nv * 2)?);
                }
                siphon::Qwen4LayerType::FullAttention => {
                    qsa_idx_tail_hist.push(
                        stream.alloc_zeros::<bf16>(MAX_QWEN4_VERIFY * 4 * cfg.indexer_head_dim)?,
                    );
                    qsa_leaf_k_comp.push(stream.alloc_zeros::<bf16>(cfg.indexer_head_dim)?);
                }
            }
        }
        let ple_conv_hist = if has_ple {
            Some(stream.alloc_zeros::<bf16>(MAX_QWEN4_VERIFY * 9 * hc_h)?)
        } else {
            None
        };
        let tree_enabled = std::env::var("SIPHON_MTP_TREE").ok().as_deref() != Some("0");

        Ok(Self {
            gdn_conv_hist,
            gdn_rec_k,
            gdn_rec_v,
            gdn_rec_db,
            ple_conv_hist,
            qsa_idx_tail_hist,
            qsa_leaf_k_comp,
            branch_parent_dev: stream.alloc_zeros::<i32>(1)?,
            tree_enabled,
            tree_branched_rounds: 0,
            tree_leaf_wins: 0,
            verify_logits: stream.alloc_zeros::<bf16>(MAX_QWEN4_VERIFY * cfg.vocab_size)?,
            verify_preds: stream.alloc_zeros::<u32>(MAX_QWEN4_VERIFY)?,
            verify_sample_out: stream.alloc_zeros::<i32>(MAX_QWEN4_VERIFY)?,
            verify_preds_host: PinnedBuf::zeros(stream, MAX_QWEN4_VERIFY)?,
            verify_sample_host: PinnedBuf::zeros(stream, MAX_QWEN4_VERIFY)?,
            verify_graphs: GraphCache::default(),
            commit_graphs: GraphCache::default(),
            commit_devslot_graphs: GraphCache::default(),
            gdn_commit_ptrs: None,
            qsa_commit_ptrs: None,
            ple_commit_ptrs: None,
            num_ple_layers: 0,
            slot_dev: stream.alloc_zeros::<i32>(1)?,
            ple_hist_dev: stream.alloc_zeros::<i64>(2)?,
            accept_out_dev: stream.alloc_zeros::<u32>(11)?,
            accept_out_host: PinnedBuf::zeros(stream, 11)?,
            commit_done_event: sync_event(stream)?,
            aux_commit_pending: false,
            ev_phc_start: stream
                .context()
                .new_event(None)
                .context("creating ev_phc_start")?,
            ev_phc_end: stream
                .context()
                .new_event(None)
                .context("creating ev_phc_end")?,
            ev_draft_end: stream
                .context()
                .new_event(None)
                .context("creating ev_draft_end")?,
            ev_verify_end: stream
                .context()
                .new_event(None)
                .context("creating ev_verify_end")?,
            ev_phc_valid: false,
        })
    }
}

/// Precomputed MTP `T1` + `h_mtp` produced by fusing post-verify MTP sync with the next round's
/// MTP draft LM-head execution mode (keyed in CUDA graph caches).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum MtpHeadMode {
    /// Fused NVFP4/FP8 argmax + top-1 confidence (greedy drafting).
    Greedy,
    /// Fused NVFP4 compact logits + single-CTA coupled Gumbel-max sampling (`T > 0`).
    FusedSampled,
    /// Full BF16 logits into `scratch.logits` (fallback / DMTP non-greedy T1).
    FullLogits,
}

impl MtpHeadMode {
    pub(super) const fn tag(self) -> u8 {
        match self {
            Self::FullLogits => 0,
            Self::Greedy => 1,
            Self::FusedSampled => 2,
        }
    }
}

/// Encodes `Sampling` into `race::DraftRace` (`8 × u32`) for fused device-side Gumbel-max drafting.
pub(super) fn draft_race_words(sampling: Sampling) -> [u32; 8] {
    [
        sampling.temperature.to_bits(),
        sampling.seed as u32,
        (sampling.seed >> 32) as u32,
        sampling.top_k.min(i32::MAX as u32),
        sampling.top_p.to_bits(),
        sampling.min_p.to_bits(),
        1.0_f32.to_bits(),
        0,
    ]
}

/// Metadata when a fused post-verify MTP pass has already computed the next round's
/// `T1` proposal at the end of a speculative round.
#[derive(Clone, Copy, Debug)]
pub(super) struct PendingMtpT1 {
    /// Target sequence position at which this `T1` proposes the next token.
    pub(super) pos: usize,
    /// Anchor (`root_token`) that was fed to MTP to produce this `T1`.
    pub(super) root_token: u32,
    /// `true` when produced with fused argmax (only `pending_t1_tok` is valid, not `scratch.logits`).
    pub(super) greedy_only: bool,
    /// Sampling parameters when `pending_t1_tok` was produced by `MtpHeadMode::FusedSampled`.
    pub(super) sampled_for: Option<Sampling>,
}

/// Draft-only Four-Over-Six NVFP4 copy of `lm_head` (`[vocab, 2048]`, ~286 MiB) used by MTP
/// greedy drafting to cut 1-row LM-head bandwidth by ~1.8x while preserving 100% full-vocab
/// coverage and exact top-1 softmax confidence. Target verify always uses exact FP8/BF16 `lm_head`.
pub(super) struct MtpNvfp4LmHead {
    pub(super) w: CudaSlice<u8>,
    pub(super) s: CudaSlice<u8>,
    pub(super) s2: CudaSlice<f32>,
    pub(super) vocab: usize,
}

impl MtpNvfp4LmHead {
    pub(super) fn from_lm_head(
        stream: &Arc<CudaStream>,
        ops: &Qwen4Ops,
        lm_head: &Qwen4DenseMatrix,
    ) -> anyhow::Result<Option<Self>> {
        if lm_head.k() != 2048 {
            return Ok(None);
        }
        let vocab = lm_head.rows();
        let k = lm_head.k();
        let mut w = stream.alloc_zeros::<u8>(vocab * (k / 2))?;
        let mut s = stream.alloc_zeros::<u8>(vocab * (k / 16))?;
        let mut s2 = stream.alloc_zeros::<f32>(vocab)?;
        match lm_head {
            Qwen4DenseMatrix::Bf16 { w: src, .. } => {
                ops.quantize_nvfp4_rows_bf16(stream, src, &mut w, &mut s, &mut s2, vocab, k)?;
            }
            Qwen4DenseMatrix::Fp8(fp8) => {
                ops.quantize_nvfp4_rows_fp8(
                    stream, &fp8.q, &fp8.scale, &mut w, &mut s, &mut s2, vocab, k,
                )?;
            }
            Qwen4DenseMatrix::Int8(_) | Qwen4DenseMatrix::Nvfp4(_) => {
                // Target `lm_head` is already fast native INT8 (`dp4a`) or NVFP4; reuse it
                // directly without duplicating ~274 MiB of VRAM on 24 GB GPUs.
                return Ok(None);
            }
        }
        stream.synchronize()?;
        Ok(Some(Self { w, s, s2, vocab }))
    }
}

/// Device buffers and CUDA graphs for bundled 1-layer MTP speculative decoding.
pub(super) struct MtpRuntime {
    /// MTP layer 0 QSA KV cache + indexer state.
    pub(super) state: QsaState,
    /// Post-step-0 `idx_tail` snapshot (`[4, indexer_head_dim]`) for exact MTP rollback.
    pub(super) idx_tail_post0: CudaSlice<bf16>,
    /// Device position counter for MTP layer 0.
    pub(super) pos_dev: CudaSlice<i32>,
    /// Logical number of `(H_i, x_{i+1})` pairs currently in MTP's KV cache.
    pub(super) pos: usize,
    /// Pre-final-mixer 4-stream hidden state of the last committed target token (`[hc_h]`).
    pub(super) last_target_hyper: CudaSlice<bf16>,
    /// Saved pre-mixer 4-stream hidden states for all verify rows (`[MAX_QWEN4_VERIFY, hc_h]`).
    pub(super) verify_hyper: CudaSlice<bf16>,
    /// MTP input token embeddings (`[max_chunk, hidden]`).
    pub(super) embed_in: CudaSlice<bf16>,
    /// Normalized MTP token embeddings (`[max_chunk, hidden]`).
    pub(super) embed_norm: CudaSlice<bf16>,
    /// Projected MTP token embeddings (`[max_chunk, hidden]`).
    pub(super) embed_proj: CudaSlice<bf16>,
    /// MTP input 4-stream hidden buffer (`[max_chunk, hc_h]`).
    pub(super) hyper_in: CudaSlice<bf16>,
    /// Normalized MTP 4-stream hidden buffer (`[max_chunk, hc_h]`).
    pub(super) hyper_norm: CudaSlice<bf16>,
    /// Projected MTP 4-stream hidden buffer (`[max_chunk, hc_h]`).
    pub(super) hyper_proj: CudaSlice<bf16>,
    /// Output 4-stream hidden buffer of a 1-token MTP draft step (`[hc_h]`).
    pub(super) hyper_out: CudaSlice<bf16>,
    /// Post-final-HC single-stream hidden state (`[hidden]`) right before `lm_head` (for DMTP T1).
    pub(super) last_h_mtp: CudaSlice<bf16>,
    /// Draft-only NVFP4 copy of `lm_head` for fast full-vocab MTP greedy + confidence.
    pub(super) nvfp4_lm_head: Option<MtpNvfp4LmHead>,
    /// Semantic spherical K-means FlashHead cluster index (`~3.5 MiB`) for fast language-agnostic
    /// draft LM-head evaluation (`budget_tiles * 16` tokens instead of 96K-248K).
    pub(super) flashhead: Option<MtpFlashHead>,
    /// Per-16-row tile `sum_exp` partials (`[ceil(vocab / 16)]`) for exact full-vocab `T1` confidence.
    pub(super) argmax_sum_exp: CudaSlice<f32>,
    /// Per-16-row tile 2nd-best logit partials (`[ceil(vocab / 16)]`) for exact global top-2 extraction.
    pub(super) argmax_vals2: CudaSlice<f32>,
    /// Per-16-row tile 2nd-best vocab ID partials (`[ceil(vocab / 16)]`) for exact global top-2 extraction.
    pub(super) argmax_idxs2: CudaSlice<i32>,
    /// Device token ID (`u32[1]`) of the most recent MTP `T1` proposal.
    pub(super) pending_t1_tok: CudaSlice<u32>,
    /// Device top-1 softmax probability (`f32[1]`) of the most recent MTP `T1` proposal.
    pub(super) pending_t1_conf: CudaSlice<f32>,
    /// Packed 16-byte device metadata (`[top1_tok, conf1_bits, top2_tok, conf2_bits]`) for
    /// single-transfer D2H readback during adaptive greedy + 1-leaf tree drafting.
    pub(super) pending_t1_meta: CudaSlice<u32>,
    /// Pinned host bounce buffer for async `pending_t1_meta` (`[4]`) D2H readback.
    pub(super) pending_t1_meta_host: PinnedBuf<u32>,
    /// Pinned host bounce buffer for async `pending_t1_tok` (`[1]`) D2H readback.
    pub(super) pending_t1_tok_host: PinnedBuf<u32>,
    /// Pinned host bounce buffer for async `pending_t1_conf` (`[1]`) D2H readback.
    pub(super) pending_t1_conf_host: PinnedBuf<f32>,
    /// Pinned host bounce buffer for async `draft_tokens_dev` (`[MAX_QWEN4_DRAFT]`) D2H readback.
    pub(super) draft_tokens_host: PinnedBuf<u32>,
    /// Device staging buffer (`u32[MAX_QWEN4_DRAFT]`) for sync-free D2D draft chaining into verify.
    pub(super) draft_tokens_dev: CudaSlice<u32>,
    /// Device `race::DraftRace` words (`u32[8]`) for fused coupled Gumbel-max sampled drafting.
    pub(super) draft_race_dev: CudaSlice<u32>,
    /// Last `Sampling` uploaded to `draft_race_dev` (avoids redundant per-round H2D copies).
    pub(super) last_draft_race: Option<Sampling>,
    /// Device target token position (`i32[1]`) for coupled Gumbel-max draw key inside MTP graphs.
    pub(super) sample_pos_dev: CudaSlice<i32>,
    /// Metadata when a fused post-verify MTP pass has already computed next round's `T1` + `h_mtp`.
    pub(super) pending_t1: Option<PendingMtpT1>,
    /// Whether online confidence-gated dynamic-K early stopping is enabled for bundled MTP.
    pub(super) adaptive_enabled: bool,
    /// Online confidence-calibration and GPU-timing controller for adaptive-K bundled MTP.
    pub(super) adaptive: MtpAdaptiveController,
    /// Timestamp right after the previous round's Phase B verify sync (for measuring Phase C).
    pub(super) prev_verify_done: Option<Instant>,
    /// `true` when the previous round's Phase C (`commit + fused_t1`) performed no graph captures.
    pub(super) prev_phase_c_clean: bool,
    /// Cooldown rounds remaining before re-enabling the fast 64K+special MTP draft vocab shortlist
    /// (set to 16 after 2+ rare tokens in one round or 2 consecutive rounds seeing a rare token
    /// in `[65536..248000)`, e.g. CJK/multilingual generation).
    pub(super) shortlist_cooldown: u32,
    /// Consecutive rounds that emitted a token in `[65536..248000)`.
    pub(super) rare_streak: u8,
    /// Zero-latency CPU n-gram prompt/history suffix lookup drafter gated by Phase-C `T1`.
    pub(super) prompt_lookup: PromptLookup,
    /// Captured CUDA graphs for 1-token MTP draft steps, keyed on
    /// `(sparse, head_mode, shortlist, prefer_flashhead)`.
    pub(super) draft_graphs: GraphCache<(bool, MtpHeadMode, bool, bool)>,
    /// Captured CUDA graphs for post-verify MTP KV sync (`1..=MAX_QWEN4_VERIFY` rows),
    /// keyed on `(sync_rows, sparse)`.
    pub(super) sync_graphs: GraphCache<(usize, bool)>,
    /// Captured CUDA graphs for fused post-verify MTP sync + next-round `T1` proposal,
    /// keyed on `(keep_rows, sparse, head_mode, shortlist)`.
    pub(super) fused_graphs: GraphCache<(usize, bool, MtpHeadMode, bool)>,
}

/// Top-64K BPE merge head + Qwen 4 special-token tail (`[248000..vocab)`) for fast MTP drafting.
/// Adaptive MTP draft LM-head shortlist: covers `[0..96_000) U [248_000..vocab)` (~96.3K of
/// 248.3K tokens, 2.58x less NVFP4 LM-head bandwidth per draft step). Qwen4's tiktoken vocabulary
/// is >95% ASCII/English/code through token 94,336 with a sharp CJK cliff at ~96,000, so 96K
/// avoids false English cooldowns while flipping to full-vocab mode within 1-2 rounds on CJK.
pub(super) const MTP_SHORTLIST_HEAD: usize = 96_000;
pub(super) const MTP_SHORTLIST_TAIL: usize = 248_000;
pub(super) const MTP_SHORTLIST_COOLDOWN: u32 = 16;

impl MtpRuntime {
    /// Returns the static draft LM-head shortlist `(head_limit, tail_start)` when cooldown is 0.
    /// When cooldown is non-zero (e.g., CJK/multilingual tokens outside `[0..96K)`), returns `None`
    /// so `mtp_forward` automatically engages FlashHead semantic clusters instead of slow full-vocab
    /// evaluation.
    #[must_use]
    pub(super) const fn active_shortlist(&self, vocab: usize) -> Option<(usize, usize)> {
        if self.shortlist_cooldown == 0
            && vocab > MTP_SHORTLIST_TAIL
            && MTP_SHORTLIST_HEAD < MTP_SHORTLIST_TAIL
        {
            Some((MTP_SHORTLIST_HEAD, MTP_SHORTLIST_TAIL))
        } else {
            None
        }
    }

    /// Updates adaptive shortlist cooldown from target-emitted tokens so multilingual/CJK
    /// generation automatically falls back to full-vocab drafting with zero acceptance loss,
    /// while isolated rare English/code/math tokens (~2%) keep the 3.8x faster 64K shortlist active.
    pub(super) fn note_emitted_tokens(&mut self, tokens: &[u32], vocab: usize) {
        if vocab <= MTP_SHORTLIST_TAIL {
            return;
        }
        let rare_count = tokens
            .iter()
            .filter(|&&t| (MTP_SHORTLIST_HEAD..MTP_SHORTLIST_TAIL).contains(&(t as usize)))
            .count();
        if rare_count >= 2 {
            self.rare_streak = 2;
            self.shortlist_cooldown = MTP_SHORTLIST_COOLDOWN;
        } else if rare_count == 1 {
            self.rare_streak = self.rare_streak.saturating_add(1);
            if self.rare_streak >= 2 {
                self.shortlist_cooldown = MTP_SHORTLIST_COOLDOWN;
            } else {
                self.shortlist_cooldown = self.shortlist_cooldown.saturating_sub(1);
            }
        } else {
            self.rare_streak = 0;
            self.shortlist_cooldown = self.shortlist_cooldown.saturating_sub(1);
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "initializes MTP KV/scratch buffers and quantizes draft-only NVFP4 lm_head"
    )]
    pub(super) fn new(
        stream: &Arc<CudaStream>,
        linear: &DenseLinear,
        ops: &Qwen4Ops,
        lm_head: &Qwen4DenseMatrix,
        cfg: &Qwen4Config,
        capacity: usize,
        max_chunk: usize,
        kv_mode: Qwen4KvMode,
        indexer_mode: Qwen4IndexerMode,
        pools: Option<&Qwen4KvPools>,
    ) -> anyhow::Result<Self> {
        let h = cfg.hidden_size;
        let hc_h = cfg.hc_hidden_size();
        let nvfp4_lm_head = MtpNvfp4LmHead::from_lm_head(stream, ops, lm_head)?;
        let flashhead = if let Some(nv) = &nvfp4_lm_head {
            MtpFlashHead::build_or_load(stream, linear, ops, &nv.w, &nv.s, &nv.s2, nv.vocab)?
        } else if let Qwen4DenseMatrix::Nvfp4(nv) = lm_head
            && nv.k == 2048
        {
            MtpFlashHead::build_or_load(stream, linear, ops, &nv.w, &nv.s, &nv.s2, nv.rows)?
        } else {
            None
        };
        let tiles = cfg.vocab_size.div_ceil(16);
        let prompt_lookup_enabled =
            std::env::var("SIPHON_PROMPT_LOOKUP").ok().as_deref() != Some("0");

        Ok(Self {
            state: QsaState::alloc(stream, capacity, cfg, kv_mode, indexer_mode, pools)?,
            idx_tail_post0: stream.alloc_zeros::<bf16>(4 * cfg.indexer_head_dim)?,
            pos_dev: stream.alloc_zeros::<i32>(2)?,
            pos: 0,
            last_target_hyper: stream.alloc_zeros::<bf16>(hc_h)?,
            verify_hyper: stream.alloc_zeros::<bf16>(MAX_QWEN4_VERIFY * hc_h)?,
            embed_in: stream.alloc_zeros::<bf16>(max_chunk * h)?,
            embed_norm: stream.alloc_zeros::<bf16>(max_chunk * h)?,
            embed_proj: stream.alloc_zeros::<bf16>(max_chunk * h)?,
            hyper_in: stream.alloc_zeros::<bf16>(max_chunk * hc_h)?,
            hyper_norm: stream.alloc_zeros::<bf16>(max_chunk * hc_h)?,
            hyper_proj: stream.alloc_zeros::<bf16>(max_chunk * hc_h)?,
            hyper_out: stream.alloc_zeros::<bf16>(hc_h)?,
            last_h_mtp: stream.alloc_zeros::<bf16>(h)?,
            nvfp4_lm_head,
            flashhead,
            argmax_sum_exp: stream.alloc_zeros::<f32>(tiles)?,
            argmax_vals2: stream.alloc_zeros::<f32>(tiles)?,
            argmax_idxs2: stream.alloc_zeros::<i32>(tiles)?,
            pending_t1_tok: stream.alloc_zeros::<u32>(1)?,
            pending_t1_conf: stream.alloc_zeros::<f32>(1)?,
            pending_t1_meta: stream.alloc_zeros::<u32>(4)?,
            pending_t1_meta_host: PinnedBuf::zeros(stream, 4)?,
            pending_t1_tok_host: PinnedBuf::zeros(stream, 1)?,
            pending_t1_conf_host: PinnedBuf::zeros(stream, 1)?,
            draft_tokens_host: PinnedBuf::zeros(stream, MAX_QWEN4_DRAFT)?,
            draft_tokens_dev: stream.alloc_zeros::<u32>(MAX_QWEN4_DRAFT)?,
            draft_race_dev: stream.alloc_zeros::<u32>(8)?,
            last_draft_race: None,
            sample_pos_dev: stream.alloc_zeros::<i32>(2)?,
            pending_t1: None,
            adaptive_enabled: true,
            adaptive: MtpAdaptiveController::default(),
            prev_verify_done: None,
            prev_phase_c_clean: false,
            shortlist_cooldown: 0,
            rare_streak: 0,
            prompt_lookup: PromptLookup::new(prompt_lookup_enabled),
            draft_graphs: GraphCache::default(),
            sync_graphs: GraphCache::default(),
            fused_graphs: GraphCache::default(),
        })
    }

    pub(super) fn reset(&mut self, stream: &Arc<CudaStream>) -> anyhow::Result<()> {
        stream.memset_zeros(&mut self.pos_dev)?;
        stream.memset_zeros(&mut self.state.idx_tail)?;
        stream.memset_zeros(&mut self.idx_tail_post0)?;
        self.pos = 0;
        self.pending_t1 = None;
        self.last_draft_race = None;
        self.adaptive.reset_sequence();
        self.prev_verify_done = None;
        self.prev_phase_c_clean = false;
        self.shortlist_cooldown = 0;
        self.rare_streak = 0;
        self.prompt_lookup.reset();
        Ok(())
    }
}

#[derive(Debug)]
pub(super) struct Scratch {
    pub(super) max_chunk: usize,
    pub(super) max_groups: usize,
    pub(super) token_ids: CudaSlice<u32>,
    pub(super) next_token: CudaSlice<u32>,
    pub(super) pos_dev: CudaSlice<i32>,
    pub(super) hyper: CudaSlice<bf16>,
    pub(super) hyper_normed: CudaSlice<bf16>,
    pub(super) hc_down: CudaSlice<bf16>,
    pub(super) hc_down_partials: CudaSlice<f32>,
    pub(super) hc_up: CudaSlice<bf16>,
    pub(super) hc_inj_logits: CudaSlice<bf16>,
    pub(super) hc_inj_w: CudaSlice<f32>,
    pub(super) hc_inv_rms: CudaSlice<f32>,
    pub(super) mixed: CudaSlice<bf16>,
    pub(super) block_out: CudaSlice<bf16>,
    // Shared scratch reused across PLE / GDN / QSA
    pub(super) qkv: CudaSlice<bf16>,
    pub(super) conv_qkv: CudaSlice<bf16>,
    pub(super) z_or_q: CudaSlice<bf16>,
    pub(super) core_or_gate: CudaSlice<bf16>,
    pub(super) normed_or_attn: CudaSlice<bf16>,
    pub(super) b_in: CudaSlice<bf16>,
    pub(super) a_in: CudaSlice<bf16>,
    pub(super) k_proj: CudaSlice<bf16>,
    pub(super) v_proj: CudaSlice<bf16>,
    pub(super) idx_qk: CudaSlice<bf16>,
    pub(super) q_idx: CudaSlice<bf16>,
    pub(super) selected_groups: CudaSlice<i32>,
    pub(super) idx_scores: CudaSlice<f32>,
    pub(super) qsa_host_stage: Option<QsaHostStage>,
    pub(super) qsa_split: Option<QsaSplitScratch>,
    pub(super) gdn_chunk: GdnChunkScratch,
    pub(super) ple_embed: CudaSlice<bf16>,
    pub(super) ple_val: CudaSlice<bf16>,
    // MoE scratch
    pub(super) router_logits: CudaSlice<bf16>,
    pub(super) router_done: CudaSlice<u32>,
    pub(super) gdn_qk_done: CudaSlice<u32>,
    pub(super) gdn_head_done: CudaSlice<u32>,
    pub(super) topk_ids: CudaSlice<i32>,
    pub(super) topk_weights: CudaSlice<f32>,
    pub(super) moe_dedup_meta: CudaSlice<u32>,
    pub(super) moe_dedup_count: CudaSlice<i32>,
    pub(super) moe_down_part: CudaSlice<bf16>,
    pub(super) shared_gate_proj: CudaSlice<bf16>,
    pub(super) shared_up_proj: CudaSlice<bf16>,
    pub(super) shared_act: CudaSlice<bf16>,
    pub(super) shared_out: CudaSlice<bf16>,
    pub(super) shared_gate: CudaSlice<bf16>,
    pub(super) expert_mid: CudaSlice<bf16>,
    pub(super) expert_group: Qwen4ExpertGroupScratch,
    // Output logits for the last row (`[vocab_size]`)
    pub(super) logits: CudaSlice<bf16>,
    // Fused LM-head tile-argmax partials (`[MAX_QWEN4_BATCH, ceil(vocab_size / 16)]`)
    pub(super) argmax_vals: CudaSlice<f32>,
    pub(super) argmax_idxs: CudaSlice<i32>,
    pub(super) sample_out: CudaSlice<i32>,
}

impl Scratch {
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "allocates all Qwen 4 activation, GDN chunk, QSA, PLE, and MoE scratch buffers in one place"
    )]
    pub(super) fn new(
        stream: &Arc<CudaStream>,
        cfg: &Qwen4Config,
        max_chunk: usize,
        max_groups: usize,
        kv_mode: Qwen4KvMode,
        need_verify: bool,
        high_headroom: bool,
        low_headroom: bool,
    ) -> anyhow::Result<Self> {
        let h = cfg.hidden_size;
        let hc_h = cfg.hc_hidden_size();
        let conv_dim = cfg
            .linear_conv_dim()
            .max(cfg.num_attention_heads * cfg.head_dim * 2);
        let v_dim = cfg
            .linear_value_dim()
            .max(cfg.num_attention_heads * cfg.head_dim);
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let idx_dim = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim;
        let group_budget = cfg.indexer_budget / cfg.indexer_compress_ratio;

        Ok(Self {
            max_chunk,
            max_groups,
            token_ids: stream.alloc_zeros::<u32>(max_chunk)?,
            next_token: stream.alloc_zeros::<u32>(1)?,
            pos_dev: stream.alloc_zeros::<i32>(2)?,
            hyper: stream.alloc_zeros::<bf16>(max_chunk * hc_h)?,
            hyper_normed: stream.alloc_zeros::<bf16>(max_chunk * hc_h)?,
            hc_down: stream.alloc_zeros::<bf16>(max_chunk * cfg.hc_lowrank)?,
            hc_down_partials: stream
                .alloc_zeros::<f32>(8 * 64 * (cfg.hc_lowrank + cfg.hc_count))?,
            hc_up: stream.alloc_zeros::<bf16>(max_chunk * hc_h)?,
            hc_inj_logits: stream.alloc_zeros::<bf16>(max_chunk * cfg.hc_count)?,
            hc_inj_w: stream.alloc_zeros::<f32>(max_chunk * cfg.hc_count)?,
            hc_inv_rms: stream.alloc_zeros::<f32>(max_chunk * cfg.hc_count)?,
            mixed: stream.alloc_zeros::<bf16>(max_chunk * h)?,
            block_out: stream.alloc_zeros::<bf16>(max_chunk * h)?,
            qkv: stream.alloc_zeros::<bf16>(max_chunk * conv_dim)?,
            conv_qkv: stream.alloc_zeros::<bf16>(max_chunk * conv_dim)?,
            z_or_q: stream.alloc_zeros::<bf16>(max_chunk * v_dim)?,
            core_or_gate: stream.alloc_zeros::<bf16>(max_chunk * v_dim)?,
            normed_or_attn: stream.alloc_zeros::<bf16>(max_chunk * v_dim)?,
            b_in: stream.alloc_zeros::<bf16>(max_chunk * cfg.linear_num_value_heads)?,
            a_in: stream.alloc_zeros::<bf16>(max_chunk * cfg.linear_num_value_heads)?,
            k_proj: stream.alloc_zeros::<bf16>(max_chunk * kv_dim)?,
            v_proj: stream.alloc_zeros::<bf16>(max_chunk * kv_dim)?,
            idx_qk: stream.alloc_zeros::<bf16>(max_chunk * idx_dim)?,
            q_idx: stream
                .alloc_zeros::<bf16>(max_chunk * cfg.indexer_n_heads * cfg.indexer_head_dim)?,
            selected_groups: stream.alloc_zeros::<i32>(max_chunk * group_budget)?,
            idx_scores: {
                let mg = max_groups.max(1);
                let min_tile = if low_headroom {
                    IDX_SCORE_LOW_TILE
                } else {
                    IDX_SCORE_TILE
                };
                let max_floats = if high_headroom {
                    IDX_SCORE_HIGH_MAX_FLOATS
                } else {
                    IDX_SCORE_MAX_FLOATS
                };
                let score_rows = (max_floats / mg).max(min_tile).min(max_chunk);
                stream.alloc_zeros::<f32>(score_rows * mg)?
            },
            qsa_host_stage: if matches!(kv_mode, Qwen4KvMode::Fp8Host | Qwen4KvMode::Nvfp4Host) {
                Some(QsaHostStage::new(
                    stream,
                    cfg.num_key_value_heads,
                    cfg.head_dim,
                    max_chunk,
                    max_groups,
                )?)
            } else {
                None
            },
            qsa_split: if kv_mode == Qwen4KvMode::Fp8 {
                let split_rows = if need_verify { MAX_QWEN4_VERIFY } else { 1 };
                Some(QsaSplitScratch::new(
                    stream,
                    split_rows,
                    cfg.num_attention_heads,
                    cfg.head_dim,
                )?)
            } else {
                None
            },
            gdn_chunk: GdnChunkScratch::new(
                stream,
                max_chunk.min(HIGH_HEADROOM_QWEN4_CHUNK),
                cfg.linear_num_key_heads,
                cfg.linear_num_value_heads,
            )?,
            ple_embed: stream.alloc_zeros::<bf16>(max_chunk * cfg.ple_dim())?,
            ple_val: stream.alloc_zeros::<bf16>(max_chunk * h)?,
            router_logits: stream.alloc_zeros::<bf16>(max_chunk * cfg.num_experts)?,
            router_done: stream.alloc_zeros::<u32>(1)?,
            gdn_qk_done: stream.alloc_zeros::<u32>(cfg.linear_num_key_heads.max(1))?,
            gdn_head_done: stream.alloc_zeros::<u32>(cfg.linear_num_value_heads.max(1))?,
            topk_ids: stream.alloc_zeros::<i32>(max_chunk * cfg.num_experts_per_tok)?,
            topk_weights: stream.alloc_zeros::<f32>(max_chunk * cfg.num_experts_per_tok)?,
            moe_dedup_meta: stream.alloc_zeros::<u32>(cfg.num_experts * 12)?,
            moe_dedup_count: stream.alloc_zeros::<i32>(2)?,
            moe_down_part: stream.alloc_zeros::<bf16>(64 * cfg.num_experts_per_tok * h)?,
            shared_gate_proj: stream
                .alloc_zeros::<bf16>(max_chunk * cfg.shared_expert_intermediate_size)?,
            shared_up_proj: stream
                .alloc_zeros::<bf16>(max_chunk * cfg.shared_expert_intermediate_size)?,
            shared_act: stream
                .alloc_zeros::<bf16>(max_chunk * cfg.shared_expert_intermediate_size)?,
            shared_out: stream.alloc_zeros::<bf16>(max_chunk * h)?,
            shared_gate: stream.alloc_zeros::<bf16>(max_chunk)?,
            expert_mid: stream.alloc_zeros::<bf16>(
                max_chunk * cfg.num_experts_per_tok * cfg.moe_intermediate_size,
            )?,
            expert_group: Qwen4ExpertGroupScratch::new(
                stream,
                max_chunk,
                cfg.num_experts_per_tok,
                cfg.num_experts,
                h,
            )?,
            logits: stream.alloc_zeros::<bf16>(cfg.vocab_size)?,
            argmax_vals: {
                let argmax_rows = if need_verify { MAX_QWEN4_VERIFY } else { 1 };
                stream.alloc_zeros::<f32>(argmax_rows * cfg.vocab_size.div_ceil(16))?
            },
            argmax_idxs: {
                let argmax_rows = if need_verify { MAX_QWEN4_VERIFY } else { 1 };
                stream.alloc_zeros::<i32>(argmax_rows * cfg.vocab_size.div_ceil(16))?
            },
            sample_out: stream.alloc_zeros::<i32>(1)?,
        })
    }
}
