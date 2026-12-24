//! Persistent low-latency spin-then-park worker pool (`T16CpuPool`) for hybrid GPU+CPU MoE.

use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use super::{
    T16HostExpertView, T16QuantInput, dot_t16_2rows_multi_i8, dot_t16_4rows_i8, quantize_t16_chunk,
};
use crate::t16::t16_chunk_bytes;
use crate::t16_simd_affinity::{ensure_t16_caller_pinned, pin_t16_worker};

const DEFAULT_WORKER_SPIN_US: u64 = 3_000;
const INLINE_QUANTIZE_MAX_CHUNKS: usize = 32;
const GROUPED_STACK_M: usize = 64;

fn default_worker_spin_duration() -> Duration {
    static SPIN: OnceLock<Duration> = OnceLock::new();
    *SPIN.get_or_init(|| {
        let us = std::env::var("SIPHON_T16_SPIN_US")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .unwrap_or(DEFAULT_WORKER_SPIN_US);
        Duration::from_micros(us)
    })
}

#[inline]
pub(super) fn clipped_swiglu_f32(g: f32, u: f32, swiglu_limit: f32) -> f32 {
    let g_c = if swiglu_limit > 0.0 {
        g.min(swiglu_limit)
    } else {
        g
    };
    let u_c = if swiglu_limit > 0.0 {
        u.clamp(-swiglu_limit, swiglu_limit)
    } else {
        u
    };
    (g_c / (1.0 + (-g_c).exp())) * u_c
}

#[derive(Clone, Copy)]
struct GroupTokenEntry {
    active_tok: usize,
    tok_idx: usize,
    weight: f32,
}

#[derive(Clone, Copy)]
struct GroupedExpert {
    w1_ptr_key: usize,
    w2_ptr_key: usize,
    w3_ptr_key: usize,
    view: T16HostExpertView<'static>,
    entry_start: usize,
    entry_len: usize,
}

#[derive(Clone, Copy)]
enum PhaseJob {
    Idle,
    QuantizeChunks {
        src_ptr: *const f32,
        src_stride: usize,
        src_indices_ptr: *const usize,
        dst_ptr: *mut T16QuantInput,
        n_vecs: usize,
        n_chunks: usize,
    },
    Phase1Grouped {
        groups_ptr: *const GroupedExpert,
        n_groups: usize,
        entries_ptr: *const GroupTokenEntry,
        group_qx_ptrs: *const *const T16QuantInput,
        qxs_ptr: *const T16QuantInput,
        hiddens_ptr: *mut f32,
        d: usize,
        inter: usize,
        swiglu_limit: f32,
    },
    Phase2Grouped {
        groups_ptr: *const GroupedExpert,
        n_groups: usize,
        entries_ptr: *const GroupTokenEntry,
        group_qh_ptrs: *const *const T16QuantInput,
        qhs_ptr: *const T16QuantInput,
        outs_accum_ptr: *mut f32,
        d: usize,
        inter: usize,
    },
}

// SAFETY: `PhaseJob` raw pointers live for the exact duration of synchronous `dispatch_phase`.
unsafe impl Send for PhaseJob {}
unsafe impl Sync for PhaseJob {}

struct PoolShared {
    num_threads: usize,
    spin_duration: Duration,
    job_gen: AtomicU64,
    done_count: AtomicUsize,
    shutdown: AtomicBool,
    parked_count: AtomicUsize,
    job: UnsafeCell<PhaseJob>,
    park_mu: Mutex<()>,
    park_cv: Condvar,
}

// SAFETY: `job` is mutated exclusively under `T16CpuPool::scratch` before incrementing `job_gen`.
unsafe impl Sync for PoolShared {}

#[repr(transparent)]
#[derive(Clone, Copy)]
struct SendQuantPtr(*const T16QuantInput);
// SAFETY: accessed only under `Mutex<PoolScratch>` while backing `Vec`s stay pinned in place.
unsafe impl Send for SendQuantPtr {}

#[derive(Default)]
struct PoolScratch {
    qxs: Vec<T16QuantInput>,
    hiddens: Vec<f32>,
    qhs: Vec<T16QuantInput>,
    grouped_experts: Vec<GroupedExpert>,
    group_entries: Vec<GroupTokenEntry>,
    group_qx_ptrs: Vec<SendQuantPtr>,
    group_qh_ptrs: Vec<SendQuantPtr>,
    staging_entries: Vec<(usize, GroupTokenEntry)>,
    group_cursors: Vec<usize>,
    active_tok_indices: Vec<usize>,
}

#[inline]
fn prefetch_t16_row_head(codes: &[u8], row_off: usize, row_c: usize) {
    #[cfg(target_arch = "x86_64")]
    if row_off < codes.len() {
        use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
        unsafe {
            let p = codes.as_ptr().add(row_off);
            _mm_prefetch::<_MM_HINT_T0>(p.cast());
            if row_c > 64 && row_off + 64 < codes.len() {
                _mm_prefetch::<_MM_HINT_T0>(p.add(64).cast());
            }
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (codes, row_off, row_c);
}

#[inline]
fn prefetch_t16_4rows_head(codes: &[u8], r_start: usize, row_c: usize) {
    for i in 0..4 {
        prefetch_t16_row_head(codes, (r_start + i) * row_c, row_c);
    }
}

struct WorkerDoneGuard<'a>(&'a AtomicUsize);
impl Drop for WorkerDoneGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::Release);
    }
}

#[inline]
const fn shard_range(total: usize, tid: usize, num_threads: usize) -> (usize, usize) {
    (
        (total * tid) / num_threads,
        (total * (tid + 1)) / num_threads,
    )
}

#[inline]
#[expect(
    clippy::too_many_arguments,
    reason = "inner tile helper with precomputed strides"
)]
fn run_phase1_block16(
    exp: &T16HostExpertView<'_>,
    qx: &T16QuantInput,
    hidden_dst: &mut [f32],
    r0: usize,
    w1_row_c: usize,
    w1_row_s: usize,
    w3_row_c: usize,
    w3_row_s: usize,
    swiglu_limit: f32,
) {
    for sub in (0..16).step_by(4) {
        let r = r0 + sub;
        prefetch_t16_4rows_head(exp.w3_codes, r, w3_row_c);
        let g = dot_t16_4rows_i8(
            &exp.w1_codes[r * w1_row_c..(r + 4) * w1_row_c],
            &exp.w1_scales_le[r * w1_row_s..(r + 4) * w1_row_s],
            w1_row_c,
            w1_row_s,
            exp.w1_k,
            exp.group_shift,
            qx,
        );
        if sub + 4 < 16 {
            prefetch_t16_4rows_head(exp.w1_codes, r + 4, w1_row_c);
        }
        let u = dot_t16_4rows_i8(
            &exp.w3_codes[r * w3_row_c..(r + 4) * w3_row_c],
            &exp.w3_scales_le[r * w3_row_s..(r + 4) * w3_row_s],
            w3_row_c,
            w3_row_s,
            exp.w3_k,
            exp.group_shift,
            qx,
        );
        for i in 0..4 {
            hidden_dst[sub + i] = clipped_swiglu_f32(g[i], u[i], swiglu_limit);
        }
    }
}

#[inline]
fn run_phase2_range(
    exp: &T16HostExpertView<'_>,
    weight: f32,
    qh: &T16QuantInput,
    out_dst: &mut [f32],
    r_start: usize,
    r_end: usize,
    inter: usize,
) {
    let w2_row_c = (inter / 256) * t16_chunk_bytes(exp.w2_k);
    let w2_row_s = (inter >> (exp.group_shift & 0x1FFF_FFFF)) * 2;
    for r in (r_start..r_end).step_by(4) {
        if r + 4 < r_end {
            prefetch_t16_4rows_head(exp.w2_codes, r + 4, w2_row_c);
        }
        let y = dot_t16_4rows_i8(
            &exp.w2_codes[r * w2_row_c..(r + 4) * w2_row_c],
            &exp.w2_scales_le[r * w2_row_s..(r + 4) * w2_row_s],
            w2_row_c,
            w2_row_s,
            exp.w2_k,
            exp.group_shift,
            qh,
        );
        let local = r - r_start;
        for i in 0..4 {
            out_dst[local + i] += weight * y[i];
        }
    }
}

#[expect(clippy::too_many_lines, reason = "central worker phase dispatcher")]
fn execute_phase_job(job: PhaseJob, tid: usize, num_threads: usize) {
    match job {
        PhaseJob::Idle => {}
        PhaseJob::QuantizeChunks {
            src_ptr,
            src_stride,
            src_indices_ptr,
            dst_ptr,
            n_vecs,
            n_chunks,
        } => {
            let (c0, c1) = shard_range(n_vecs * n_chunks, tid, num_threads);
            for c in c0..c1 {
                let (v, ch) = (c / n_chunks, c % n_chunks);
                unsafe {
                    let src_v = if src_indices_ptr.is_null() {
                        v
                    } else {
                        *src_indices_ptr.add(v)
                    };
                    let src_slice =
                        std::slice::from_raw_parts(src_ptr.add(src_v * src_stride + ch * 256), 256);
                    let q_ptr = dst_ptr.add(v);
                    let out_i8 = std::slice::from_raw_parts_mut(
                        (*q_ptr).x_i8.as_mut_ptr().add(ch * 256),
                        256,
                    );
                    let (sc, sum) = quantize_t16_chunk(src_slice, out_i8);
                    *(*q_ptr).x_scales.as_mut_ptr().add(ch) = sc;
                    *(*q_ptr).x_sums.as_mut_ptr().add(ch) = sum;
                }
            }
        }
        PhaseJob::Phase1Grouped {
            groups_ptr,
            n_groups,
            entries_ptr,
            group_qx_ptrs,
            qxs_ptr,
            hiddens_ptr,
            d,
            inter,
            swiglu_limit,
        } => {
            let blocks_per_exp = inter / 16;
            let groups = unsafe { std::slice::from_raw_parts(groups_ptr, n_groups) };
            let run_group = |grp: GroupedExpert, blk_in_exp: usize, end_in_exp: usize| {
                if blk_in_exp >= end_in_exp {
                    return;
                }
                let exp = &grp.view;
                let gshift = exp.group_shift & 0x1FFF_FFFF;
                let (w1_c, w1_s) = ((d / 256) * t16_chunk_bytes(exp.w1_k), (d >> gshift) * 2);
                let (w3_c, w3_s) = ((d / 256) * t16_chunk_bytes(exp.w3_k), (d >> gshift) * 2);
                if grp.entry_len == 1 {
                    let entry = unsafe { *entries_ptr.add(grp.entry_start) };
                    let qx = unsafe { &*qxs_ptr.add(entry.active_tok) };
                    for b in blk_in_exp..end_in_exp {
                        let r0 = b * 16;
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(
                                hiddens_ptr.add(grp.entry_start * inter + r0),
                                16,
                            )
                        };
                        run_phase1_block16(exp, qx, dst, r0, w1_c, w1_s, w3_c, w3_s, swiglu_limit);
                    }
                    return;
                }
                let m = grp.entry_len;
                let qx_slice =
                    unsafe { std::slice::from_raw_parts(group_qx_ptrs.add(grp.entry_start), m) };
                let (mut s_buf, mut h_buf) = ([0.0_f32; 4 * GROUPED_STACK_M], Vec::new());
                let buf: &mut [f32] = if m <= GROUPED_STACK_M {
                    &mut s_buf[..4 * m]
                } else {
                    h_buf.resize(4 * m, 0.0);
                    &mut h_buf
                };
                let (ab, cd) = buf.split_at_mut(2 * m);
                let ((g0, g1), (u0, u1)) = (ab.split_at_mut(m), cd.split_at_mut(m));
                for r in (blk_in_exp * 16..end_in_exp * 16).step_by(2) {
                    if r + 2 < end_in_exp * 16 {
                        for off in [2, 3] {
                            prefetch_t16_row_head(exp.w1_codes, (r + off) * w1_c, w1_c);
                            prefetch_t16_row_head(exp.w3_codes, (r + off) * w3_c, w3_c);
                        }
                    }
                    unsafe {
                        dot_t16_2rows_multi_i8(
                            &exp.w1_codes[r * w1_c..(r + 2) * w1_c],
                            &exp.w1_scales_le[r * w1_s..(r + 2) * w1_s],
                            w1_c,
                            w1_s,
                            exp.w1_k,
                            exp.group_shift,
                            qx_slice,
                            g0,
                            g1,
                        );
                        dot_t16_2rows_multi_i8(
                            &exp.w3_codes[r * w3_c..(r + 2) * w3_c],
                            &exp.w3_scales_le[r * w3_s..(r + 2) * w3_s],
                            w3_c,
                            w3_s,
                            exp.w3_k,
                            exp.group_shift,
                            qx_slice,
                            u0,
                            u1,
                        );
                    }
                    for j in 0..m {
                        unsafe {
                            let base = hiddens_ptr.add((grp.entry_start + j) * inter + r);
                            *base = clipped_swiglu_f32(g0[j], u0[j], swiglu_limit);
                            *base.add(1) = clipped_swiglu_f32(g1[j], u1[j], swiglu_limit);
                        }
                    }
                }
            };
            if blocks_per_exp >= num_threads {
                for (g_idx, &grp) in groups.iter().enumerate() {
                    let (b0, b1) =
                        shard_range(blocks_per_exp, (tid + g_idx) % num_threads, num_threads);
                    run_group(grp, b0, b1);
                }
            } else {
                let (b0, b1) = shard_range(n_groups * blocks_per_exp, tid, num_threads);
                let mut blk = b0;
                while blk < b1 {
                    let (g_idx, blk_in_exp) = (blk / blocks_per_exp, blk % blocks_per_exp);
                    let end_in_exp = (b1 - g_idx * blocks_per_exp).min(blocks_per_exp);
                    run_group(groups[g_idx], blk_in_exp, end_in_exp);
                    blk += end_in_exp - blk_in_exp;
                }
            }
        }
        PhaseJob::Phase2Grouped {
            groups_ptr,
            n_groups,
            entries_ptr,
            group_qh_ptrs,
            qhs_ptr,
            outs_accum_ptr,
            d,
            inter,
        } => {
            let (b0, b1) = shard_range(d / 16, tid, num_threads);
            if b0 == b1 {
                return;
            }
            let (r_start, r_end) = (b0 * 16, b1 * 16);
            let groups = unsafe { std::slice::from_raw_parts(groups_ptr, n_groups) };
            let (mut s_buf, mut h_buf) = ([0.0_f32; 2 * GROUPED_STACK_M], Vec::new());
            for grp in groups {
                let exp = &grp.view;
                if grp.entry_len == 1 {
                    let (entry, qh) = unsafe {
                        (
                            *entries_ptr.add(grp.entry_start),
                            &*qhs_ptr.add(grp.entry_start),
                        )
                    };
                    let out_dst = unsafe {
                        std::slice::from_raw_parts_mut(
                            outs_accum_ptr.add(entry.tok_idx * d + r_start),
                            r_end - r_start,
                        )
                    };
                    run_phase2_range(exp, entry.weight, qh, out_dst, r_start, r_end, inter);
                    continue;
                }
                let m = grp.entry_len;
                let w2_c = (inter / 256) * t16_chunk_bytes(exp.w2_k);
                let w2_s = (inter >> (exp.group_shift & 0x1FFF_FFFF)) * 2;
                let (entries, qh_slice) = unsafe {
                    (
                        std::slice::from_raw_parts(entries_ptr.add(grp.entry_start), m),
                        std::slice::from_raw_parts(group_qh_ptrs.add(grp.entry_start), m),
                    )
                };
                let (y0, y1) = if m <= GROUPED_STACK_M {
                    s_buf[..2 * m].split_at_mut(m)
                } else {
                    if h_buf.len() < 2 * m {
                        h_buf.resize(2 * m, 0.0);
                    }
                    h_buf[..2 * m].split_at_mut(m)
                };
                for r in (r_start..r_end).step_by(2) {
                    if r + 2 < r_end {
                        prefetch_t16_row_head(exp.w2_codes, (r + 2) * w2_c, w2_c);
                        prefetch_t16_row_head(exp.w2_codes, (r + 3) * w2_c, w2_c);
                    }
                    unsafe {
                        dot_t16_2rows_multi_i8(
                            &exp.w2_codes[r * w2_c..(r + 2) * w2_c],
                            &exp.w2_scales_le[r * w2_s..(r + 2) * w2_s],
                            w2_c,
                            w2_s,
                            exp.w2_k,
                            exp.group_shift,
                            qh_slice,
                            y0,
                            y1,
                        );
                    }
                    for (j, &ent) in entries.iter().enumerate() {
                        unsafe {
                            let dst = outs_accum_ptr.add(ent.tok_idx * d + r);
                            *dst += ent.weight * y0[j];
                            *dst.add(1) += ent.weight * y1[j];
                        }
                    }
                }
            }
        }
    }
}

fn worker_loop(shared: &PoolShared, tid: usize) {
    pin_t16_worker(tid, shared.num_threads);
    let mut seen_gen = 0_u64;
    loop {
        let mut cur_gen = shared.job_gen.load(Ordering::Acquire);
        if cur_gen == seen_gen {
            if shared.shutdown.load(Ordering::Acquire) {
                break;
            }
            let spin_start = Instant::now();
            let mut spins = 0_u32;
            loop {
                if !shared.spin_duration.is_zero() {
                    std::hint::spin_loop();
                    cur_gen = shared.job_gen.load(Ordering::Acquire);
                    if cur_gen != seen_gen || shared.shutdown.load(Ordering::Acquire) {
                        break;
                    }
                    spins = spins.wrapping_add(1);
                }
                if shared.spin_duration.is_zero()
                    || (spins.is_multiple_of(2048) && spin_start.elapsed() >= shared.spin_duration)
                {
                    let mut guard = shared
                        .park_mu
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    shared.parked_count.fetch_add(1, Ordering::SeqCst);
                    loop {
                        cur_gen = shared.job_gen.load(Ordering::SeqCst);
                        if cur_gen != seen_gen || shared.shutdown.load(Ordering::SeqCst) {
                            break;
                        }
                        guard = shared
                            .park_cv
                            .wait(guard)
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                    }
                    shared.parked_count.fetch_sub(1, Ordering::SeqCst);
                    drop(guard);
                    break;
                }
            }
        }
        if shared.shutdown.load(Ordering::Acquire) {
            break;
        }
        seen_gen = cur_gen;
        let _done = WorkerDoneGuard(&shared.done_count);
        let job = unsafe { *shared.job.get() };
        execute_phase_job(job, tid, shared.num_threads);
    }
}

fn validate_expert_view(exp: &T16HostExpertView<'_>, d: usize, inter: usize) {
    let gs = exp.group_shift & 0x1FFF_FFFF;
    assert!(
        exp.w1_codes.len() >= inter * (d / 256) * t16_chunk_bytes(exp.w1_k)
            && exp.w1_scales_le.len() >= inter * (d >> gs) * 2
    );
    assert!(
        exp.w3_codes.len() >= inter * (d / 256) * t16_chunk_bytes(exp.w3_k)
            && exp.w3_scales_le.len() >= inter * (d >> gs) * 2
    );
    assert!(
        exp.w2_codes.len() >= d * (inter / 256) * t16_chunk_bytes(exp.w2_k)
            && exp.w2_scales_le.len() >= d * (inter >> gs) * 2
    );
}

unsafe fn push_grouped_expert(
    scratch: &mut PoolScratch,
    exp: T16HostExpertView<'_>,
    active_tok: usize,
    tok: usize,
    weight: f32,
    d: usize,
    inter: usize,
) {
    validate_expert_view(&exp, d, inter);
    let (w1k, w2k, w3k) = (
        exp.w1_codes.as_ptr() as usize,
        exp.w2_codes.as_ptr() as usize,
        exp.w3_codes.as_ptr() as usize,
    );
    let group_id = if let Some(pos) = scratch.grouped_experts.iter().position(|g| {
        g.w1_ptr_key == w1k
            && g.w2_ptr_key == w2k
            && g.w3_ptr_key == w3k
            && g.view.w1_k == exp.w1_k
            && g.view.w3_k == exp.w3_k
            && g.view.w2_k == exp.w2_k
            && g.view.group_shift == exp.group_shift
    }) {
        scratch.grouped_experts[pos].entry_len += 1;
        pos
    } else {
        let id = scratch.grouped_experts.len();
        let view_static: T16HostExpertView<'static> = unsafe { std::mem::transmute(exp) };
        scratch.grouped_experts.push(GroupedExpert {
            w1_ptr_key: w1k,
            w2_ptr_key: w2k,
            w3_ptr_key: w3k,
            view: view_static,
            entry_start: 0,
            entry_len: 1,
        });
        id
    };
    scratch.staging_entries.push((
        group_id,
        GroupTokenEntry {
            active_tok,
            tok_idx: tok,
            weight,
        },
    ));
}

#[inline]
fn prepare_quant_buf(q: &mut T16QuantInput, n_chunks: usize) {
    q.n_chunks = n_chunks;
    q.x_i8.resize(n_chunks * 256, 0);
    q.x_scales.resize(n_chunks, 0.0);
    q.x_sums.resize(n_chunks, 0);
}

fn assert_batch_dims(xs_len: usize, out_len: usize, seq_len: usize, d: usize, inter: usize) {
    assert!(
        d > 0 && d.is_multiple_of(256),
        "d ({d}) must be a positive multiple of 256"
    );
    assert!(
        inter > 0 && inter.is_multiple_of(256),
        "inter ({inter}) must be a positive multiple of 256"
    );
    assert!(
        xs_len >= seq_len * d,
        "xs length ({xs_len}) < seq_len * d ({})",
        seq_len * d
    );
    assert!(
        out_len >= seq_len * d,
        "outs_accum length ({out_len}) < seq_len * d ({})",
        seq_len * d
    );
}

/// Persistent CPU worker pool for low-latency `T16` MoE miss execution.
pub struct T16CpuPool {
    num_threads: usize,
    pin_caller: bool,
    shared: Option<Arc<PoolShared>>,
    workers: Vec<JoinHandle<()>>,
    scratch: Mutex<PoolScratch>,
}

impl Drop for T16CpuPool {
    fn drop(&mut self) {
        if let Some(shared) = &self.shared {
            shared.shutdown.store(true, Ordering::SeqCst);
            {
                let _guard = shared
                    .park_mu
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                shared.park_cv.notify_all();
            }
            for handle in self.workers.drain(..) {
                let _ = handle.join();
            }
        }
    }
}

impl T16CpuPool {
    #[must_use]
    pub fn global() -> &'static Self {
        static POOL: OnceLock<T16CpuPool> = OnceLock::new();
        POOL.get_or_init(|| {
            let mut pool = Self::new(default_t16_cpu_threads());
            pool.pin_caller = true;
            pool
        })
    }

    #[must_use]
    pub fn new(num_threads: usize) -> Self {
        Self::with_spin_duration(num_threads, default_worker_spin_duration())
    }

    #[must_use]
    pub fn with_spin_duration(num_threads: usize, spin_duration: Duration) -> Self {
        let num_threads = num_threads.max(1);
        if num_threads == 1 {
            return Self {
                num_threads: 1,
                pin_caller: false,
                shared: None,
                workers: Vec::new(),
                scratch: Mutex::new(PoolScratch::default()),
            };
        }
        let shared = Arc::new(PoolShared {
            num_threads,
            spin_duration,
            job_gen: AtomicU64::new(0),
            done_count: AtomicUsize::new(0),
            shutdown: AtomicBool::new(false),
            parked_count: AtomicUsize::new(0),
            job: UnsafeCell::new(PhaseJob::Idle),
            park_mu: Mutex::new(()),
            park_cv: Condvar::new(),
        });
        let workers = (1..num_threads)
            .map(|tid| {
                let s = Arc::clone(&shared);
                thread::Builder::new()
                    .name(format!("t16-cpu-{tid}"))
                    .spawn(move || worker_loop(&s, tid))
                    .expect("failed to spawn T16CpuPool worker thread")
            })
            .collect();
        Self {
            num_threads,
            pin_caller: false,
            shared: Some(shared),
            workers,
            scratch: Mutex::new(PoolScratch::default()),
        }
    }

    #[must_use]
    pub const fn num_threads(&self) -> usize {
        self.num_threads
    }

    fn dispatch_phase(&self, job: PhaseJob) {
        if self.pin_caller {
            ensure_t16_caller_pinned(self.num_threads);
        }
        if let PhaseJob::QuantizeChunks {
            n_vecs, n_chunks, ..
        } = job
            && n_vecs * n_chunks <= INLINE_QUANTIZE_MAX_CHUNKS.max(self.num_threads)
        {
            execute_phase_job(job, 0, 1);
            return;
        }
        let Some(shared) = &self.shared else {
            execute_phase_job(job, 0, 1);
            return;
        };
        shared.done_count.store(0, Ordering::Relaxed);
        unsafe { *shared.job.get() = job };
        shared.job_gen.fetch_add(1, Ordering::SeqCst);
        if shared.parked_count.load(Ordering::SeqCst) > 0 {
            let _guard = shared
                .park_mu
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            shared.park_cv.notify_all();
        }
        execute_phase_job(job, 0, shared.num_threads);
        let expected = shared.num_threads - 1;
        while shared.done_count.load(Ordering::Acquire) < expected {
            std::hint::spin_loop();
        }
    }

    fn run_grouped_locked(
        &self,
        scratch: &mut PoolScratch,
        xs: &[f32],
        d: usize,
        inter: usize,
        swiglu_limit: f32,
        outs_accum: &mut [f32],
    ) {
        let (n_groups, n_entries) = (scratch.grouped_experts.len(), scratch.staging_entries.len());
        scratch.group_entries.resize(
            n_entries,
            GroupTokenEntry {
                active_tok: 0,
                tok_idx: 0,
                weight: 0.0,
            },
        );
        {
            let PoolScratch {
                grouped_experts,
                staging_entries,
                group_cursors,
                group_entries,
                ..
            } = &mut *scratch;
            let mut cursor = 0usize;
            group_cursors.reserve(n_groups);
            for grp in grouped_experts.iter_mut() {
                grp.entry_start = cursor;
                group_cursors.push(cursor);
                cursor += grp.entry_len;
            }
            for &(gid, entry) in staging_entries.iter() {
                let dst = group_cursors[gid];
                group_entries[dst] = entry;
                group_cursors[gid] = dst + 1;
            }
        }

        let (n_active, d_chunks, inter_chunks) =
            (scratch.active_tok_indices.len(), d / 256, inter / 256);
        if scratch.qxs.len() < n_active {
            scratch.qxs.resize_with(n_active, T16QuantInput::default);
        }
        for qx in &mut scratch.qxs[..n_active] {
            prepare_quant_buf(qx, d_chunks);
        }
        scratch.hiddens.resize(n_entries * inter, 0.0);
        if scratch.qhs.len() < n_entries {
            scratch.qhs.resize_with(n_entries, T16QuantInput::default);
        }
        for qh in &mut scratch.qhs[..n_entries] {
            prepare_quant_buf(qh, inter_chunks);
        }

        scratch.group_qx_ptrs.clear();
        scratch.group_qx_ptrs.reserve(n_entries);
        let qxs_base = scratch.qxs.as_ptr();
        for ent in &scratch.group_entries[..n_entries] {
            scratch
                .group_qx_ptrs
                .push(SendQuantPtr(unsafe { qxs_base.add(ent.active_tok) }));
        }
        scratch.group_qh_ptrs.clear();
        scratch.group_qh_ptrs.reserve(n_entries);
        let qh_base = scratch.qhs.as_ptr();
        for i in 0..n_entries {
            scratch
                .group_qh_ptrs
                .push(SendQuantPtr(unsafe { qh_base.add(i) }));
        }

        self.dispatch_phase(PhaseJob::QuantizeChunks {
            src_ptr: xs.as_ptr(),
            src_stride: d,
            src_indices_ptr: scratch.active_tok_indices.as_ptr(),
            dst_ptr: scratch.qxs.as_mut_ptr(),
            n_vecs: n_active,
            n_chunks: d_chunks,
        });
        self.dispatch_phase(PhaseJob::Phase1Grouped {
            groups_ptr: scratch.grouped_experts.as_ptr(),
            n_groups,
            entries_ptr: scratch.group_entries.as_ptr(),
            group_qx_ptrs: scratch.group_qx_ptrs.as_ptr().cast(),
            qxs_ptr: scratch.qxs.as_ptr(),
            hiddens_ptr: scratch.hiddens.as_mut_ptr(),
            d,
            inter,
            swiglu_limit,
        });
        self.dispatch_phase(PhaseJob::QuantizeChunks {
            src_ptr: scratch.hiddens.as_ptr(),
            src_stride: inter,
            src_indices_ptr: std::ptr::null(),
            dst_ptr: scratch.qhs.as_mut_ptr(),
            n_vecs: n_entries,
            n_chunks: inter_chunks,
        });
        self.dispatch_phase(PhaseJob::Phase2Grouped {
            groups_ptr: scratch.grouped_experts.as_ptr(),
            n_groups,
            entries_ptr: scratch.group_entries.as_ptr(),
            group_qh_ptrs: scratch.group_qh_ptrs.as_ptr().cast(),
            qhs_ptr: scratch.qhs.as_ptr(),
            outs_accum_ptr: outs_accum.as_mut_ptr(),
            d,
            inter,
        });
    }

    pub fn run_experts_swiglu_accumulate(
        &self,
        x: &[f32],
        experts: &[(T16HostExpertView<'_>, f32)],
        d: usize,
        inter: usize,
        swiglu_limit: f32,
        out_accum: &mut [f32],
    ) {
        self.run_batch_inner(
            x,
            std::slice::from_ref(&experts),
            |v| v,
            d,
            inter,
            swiglu_limit,
            out_accum,
        );
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "shared generic batch MoE entry point"
    )]
    fn run_batch_inner<'a, T, S, F>(
        &self,
        xs: &[f32],
        token_items: &[S],
        resolve: F,
        d: usize,
        inter: usize,
        swiglu_limit: f32,
        outs_accum: &mut [f32],
    ) where
        T: Copy,
        S: AsRef<[(T, f32)]>,
        F: Fn(T) -> T16HostExpertView<'a>,
    {
        if token_items.iter().all(|exps| exps.as_ref().is_empty()) {
            return;
        }
        assert_batch_dims(xs.len(), outs_accum.len(), token_items.len(), d, inter);
        let mut scratch = self
            .scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        scratch.grouped_experts.clear();
        scratch.group_entries.clear();
        scratch.staging_entries.clear();
        scratch.group_cursors.clear();
        scratch.active_tok_indices.clear();
        for (tok, exps) in token_items.iter().enumerate() {
            let exps = exps.as_ref();
            if exps.is_empty() {
                continue;
            }
            let active_tok = scratch.active_tok_indices.len();
            scratch.active_tok_indices.push(tok);
            for &(item, weight) in exps {
                unsafe {
                    push_grouped_expert(
                        &mut scratch,
                        resolve(item),
                        active_tok,
                        tok,
                        weight,
                        d,
                        inter,
                    );
                }
            }
        }
        self.run_grouped_locked(&mut scratch, xs, d, inter, swiglu_limit, outs_accum);
        scratch.grouped_experts.clear();
    }

    pub fn run_experts_batch_swiglu_accumulate(
        &self,
        xs: &[f32],
        token_experts: &[Vec<(T16HostExpertView<'_>, f32)>],
        d: usize,
        inter: usize,
        swiglu_limit: f32,
        outs_accum: &mut [f32],
    ) {
        self.run_batch_inner(xs, token_experts, |v| v, d, inter, swiglu_limit, outs_accum);
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "zero-alloc indexed batch MoE entry point"
    )]
    pub fn run_experts_indexed_batch_swiglu_accumulate<'a, F>(
        &self,
        xs: &[f32],
        token_expert_ids: &[Vec<(usize, f32)>],
        view_fn: F,
        d: usize,
        inter: usize,
        swiglu_limit: f32,
        outs_accum: &mut [f32],
    ) where
        F: Fn(usize) -> T16HostExpertView<'a>,
    {
        self.run_batch_inner(
            xs,
            token_expert_ids,
            view_fn,
            d,
            inter,
            swiglu_limit,
            outs_accum,
        );
    }
}

fn default_t16_cpu_threads() -> usize {
    if let Ok(raw) = std::env::var("SIPHON_T16_CPU_THREADS")
        && let Ok(n) = raw.trim().parse::<usize>()
        && n > 0
    {
        return n;
    }
    let avail = thread::available_parallelism().map_or(4, std::num::NonZeroUsize::get);
    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    {
        if avail >= 8 {
            ((avail * 2) / 3).clamp(4, 12)
        } else {
            avail.max(1)
        }
    }
    #[cfg(all(target_arch = "aarch64", not(target_os = "macos")))]
    {
        avail.clamp(1, 16)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        if avail >= 16 {
            (avail / 2).clamp(8, 16)
        } else {
            avail.max(1)
        }
    }
}
