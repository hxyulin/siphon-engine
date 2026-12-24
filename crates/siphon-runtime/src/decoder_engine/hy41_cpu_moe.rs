//! Persistent multi-core AVX-512 CPU executor for cold-miss `compressed-tensors` symmetric
//! INT4 group-128 MoE experts (`Hy4.1-flash-INT4`).
//!
//! Runs directly against zero-copy host-mmap DDR5 expert slabs while the GPU concurrently
//! computes VRAM-resident SLRU hits and the shared expert. On Ryzen 9 9950X3D (16 Zen 5 cores,
//! native 512-bit AVX-512, ~70 GB/s DDR5), each 3.48 MiB cold expert executes in ~50 µs — ~5×
//! faster than streaming it over PCIe — and batched tokens (`DFly2.1` verify / prefill) share a
//! single DDR5 weight read per unique expert.

use std::{
    cell::UnsafeCell,
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    thread::{self, JoinHandle},
};

use half::bf16;

use super::hy41_cpu::{read_bf16_at, read_u32_at, silu_f32};
use crate::t16_simd_affinity::{ensure_t16_caller_pinned, pin_t16_worker};

/// One cold-miss expert routed by one or more tokens in the current step.
pub(super) struct CpuMissExpert {
    /// Local expert ID (`0..num_experts`).
    pub(super) expert_id: usize,
    /// `(token_index, routing_weight)` pairs routed to this expert.
    pub(super) routes: Vec<(usize, f32)>,
}

/// Low-latency hybrid spin + condvar reusable barrier.
///
/// Upper 32 bits of `state` hold the monotonically advancing generation counter; lower 32 bits
/// hold the arrival count in the current generation. No thread can re-enter `wait()` for
/// generation `g + 1` until all `num_threads` threads arrive at `g`, so `(state >> 32)` inside
/// `wait(g)` can only ever be `g` or `g + 1` — eliminating both lost wakeups and preemption-induced
/// early exits.
struct SpinBarrier {
    num_threads: usize,
    state: AtomicU64,
    mu: Mutex<()>,
    cv: Condvar,
}

impl SpinBarrier {
    const fn new(num_threads: usize) -> Self {
        Self {
            num_threads,
            state: AtomicU64::new(0),
            mu: Mutex::new(()),
            cv: Condvar::new(),
        }
    }

    fn wait(&self, spin_iters: u32) {
        let prev = self.state.fetch_add(1, Ordering::AcqRel);
        let cur_epoch = (prev >> 32) as u32;
        let arrived = (prev & 0xFFFF_FFFF) as usize + 1;
        if arrived == self.num_threads {
            let next_epoch = cur_epoch.wrapping_add(1);
            self.state
                .store(u64::from(next_epoch) << 32, Ordering::Release);
            let _g = self.mu.lock().unwrap();
            self.cv.notify_all();
            return;
        }
        for _ in 0..spin_iters {
            if ((self.state.load(Ordering::Acquire) >> 32) as u32) != cur_epoch {
                return;
            }
            std::hint::spin_loop();
        }
        let mut g = self.mu.lock().unwrap();
        while ((self.state.load(Ordering::Acquire) >> 32) as u32) == cur_epoch {
            g = self.cv.wait(g).unwrap();
        }
    }
}

/// Strictly lock-step 2-phase barrier job slot shared with persistent workers.
///
/// Protocol:
/// 1. Main writes `job` while all workers are parked at `start_barrier`.
/// 2. Main crosses `start_barrier` -> all workers read `job` and run `f(tid, nt)`.
/// 3. Main and all workers cross `end_barrier` -> main clears `job` and returns.
struct JobSlot {
    shutdown: AtomicBool,
    worker_panicked: AtomicBool,
    job: UnsafeCell<Option<(*const (), *const ())>>,
    start_barrier: SpinBarrier,
    end_barrier: SpinBarrier,
}

// SAFETY: `job` is written only by the main thread before `start_barrier.wait()` and after
// `end_barrier.wait()`, and read only by workers strictly between `start_barrier.wait()` and
// `end_barrier.wait()`.
unsafe impl Sync for JobSlot {}
unsafe impl Send for JobSlot {}

/// Returns whether explicit Linux physical-core pinning is requested (`SIPHON_HY41_CPU_PIN=1`).
///
/// Default is `false` so Linux's scheduler can migrate CPU-MoE workers around co-scheduled host
/// processes instead of stalling at the lock-step barrier behind a preempted pinned core.
#[inline]
fn pin_workers_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("SIPHON_HY41_CPU_PIN")
            .is_ok_and(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "yes" | "on"))
    })
}

/// Persistent low-latency CPU worker pool for parallel AVX-512 INT4-G128 MoE miss execution.
pub(super) struct Hy41CpuInt4MoePool {
    num_threads: usize,
    slot: Arc<JobSlot>,
    workers: Vec<JoinHandle<()>>,
    // Reusable scratch buffers (eliminates per-layer malloc/free across 41 layers × every token).
    x_f32: Vec<f32>,
    x_perm: Vec<f32>,
    hidden_buf: Vec<f32>,
    route_offsets: Vec<usize>,
    thread_outs: Vec<Vec<f32>>,
}

impl Hy41CpuInt4MoePool {
    /// Creates a persistent worker pool sized to physical cores (default `min(avail, 16)`,
    /// overridable via `SIPHON_HY41_CPU_THREADS`).
    #[must_use]
    pub(super) fn new() -> Self {
        let default_threads =
            thread::available_parallelism().map_or(8, std::num::NonZeroUsize::get);
        // Prefer physical core count on SMT hosts (`32` logical -> `16` physical on 9950X3D) to
        // maximize DDR5 streaming throughput without SMT L1D thrashing.
        let auto_threads = if default_threads >= 16 {
            (default_threads / 2).clamp(8, 16)
        } else {
            default_threads.clamp(1, 16)
        };
        let num_threads = std::env::var("SIPHON_HY41_CPU_THREADS")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(auto_threads)
            .clamp(1, 32);
        Self::with_threads(num_threads)
    }

    #[must_use]
    fn with_threads(num_threads: usize) -> Self {
        let num_threads = num_threads.clamp(1, 32);
        let slot = Arc::new(JobSlot {
            shutdown: AtomicBool::new(false),
            worker_panicked: AtomicBool::new(false),
            job: UnsafeCell::new(None),
            start_barrier: SpinBarrier::new(num_threads),
            end_barrier: SpinBarrier::new(num_threads),
        });

        let mut workers = Vec::with_capacity(num_threads.saturating_sub(1));
        for tid in 1..num_threads {
            let slot_c = Arc::clone(&slot);
            workers.push(
                thread::Builder::new()
                    .name(format!("hy41-moe-cpu-{tid}"))
                    .spawn(move || worker_loop(tid, num_threads, &slot_c))
                    .expect("spawning hy41-moe-cpu worker"),
            );
        }
        Self {
            num_threads,
            slot,
            workers,
            x_f32: Vec::new(),
            x_perm: Vec::new(),
            hidden_buf: Vec::new(),
            route_offsets: Vec::new(),
            thread_outs: (0..num_threads).map(|_| Vec::new()).collect(),
        }
    }

    #[inline]
    pub(super) const fn num_threads(&self) -> usize {
        self.num_threads
    }

    /// Runs `f(tid, self.num_threads)` in strict lock-step across all `self.num_threads` threads.
    /// Every worker executes exactly once and crosses `end_barrier` before this returns.
    fn run_parallel<F: Fn(usize, usize) + Sync>(&self, f: &F) {
        let nt = self.num_threads;
        if nt <= 1 {
            f(0, 1);
            return;
        }
        let trait_obj: &(dyn Fn(usize, usize) + Sync) = f;
        // SAFETY: decompose fat pointer `(data, vtable)` for the synchronous duration of this call;
        // `start_barrier` publishes `job` and `end_barrier` guarantees all workers finish reading
        // `job` before we clear it and return.
        let parts: (*const (), *const ()) = unsafe { std::mem::transmute(trait_obj) };
        self.slot.worker_panicked.store(false, Ordering::Relaxed);
        unsafe {
            *self.slot.job.get() = Some(parts);
        }
        self.slot.start_barrier.wait(0);

        // Main thread executes shard 0; catch unwind so we always cross `end_barrier` cleanly.
        let main_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            if pin_workers_enabled() {
                ensure_t16_caller_pinned(nt);
            }
            f(0, nt);
        }));

        self.slot.end_barrier.wait(2_000);
        unsafe {
            *self.slot.job.get() = None;
        }
        if let Err(payload) = main_res {
            std::panic::resume_unwind(payload);
        }
        assert!(
            !self.slot.worker_panicked.load(Ordering::Acquire),
            "hy41-moe-cpu worker panicked during parallel MoE pass"
        );
    }

    /// Evaluates all cold-miss `Int4G128` experts in `misses` on CPU and writes the weighted sum
    /// per token into `out_bf16` (`[n_toks, exp_in_dim]` BF16).
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "fused 2-pass zero-alloc AVX-512 INT4-G128 MoE miss evaluator across gate_up + down slabs"
    )]
    pub(super) fn eval_misses(
        &mut self,
        exp_in_bf16: &[u8],
        gu_packed: &[u8],
        gu_scales: &[u8],
        dn_packed: &[u8],
        dn_scales: &[u8],
        misses: &[CpuMissExpert],
        out_bf16: &mut [u8],
        n_toks: usize,
        exp_in_dim: usize,
        inter_dim: usize,
        swiglu_limit: f32,
    ) {
        if misses.is_empty() || n_toks == 0 {
            out_bf16[..n_toks * exp_in_dim * 2].fill(0);
            return;
        }

        let in_groups = exp_in_dim / 128;
        let inter_groups = inter_dim / 128;
        let use_avx512 =
            is_avx512_usable() && exp_in_dim.is_multiple_of(128) && inter_dim.is_multiple_of(128);

        // Pre-decode all token inputs once into reusable scratch buffers.
        let x_len = n_toks * exp_in_dim;
        self.x_f32.resize(x_len, 0.0);
        for (i, dst) in self.x_f32.iter_mut().enumerate().take(x_len) {
            *dst = read_bf16_fast(exp_in_bf16, i);
        }
        if use_avx512 {
            self.x_perm.resize(x_len, 0.0);
            for t in 0..n_toks {
                permute_g128_input(
                    &self.x_f32[t * exp_in_dim..(t + 1) * exp_in_dim],
                    &mut self.x_perm[t * exp_in_dim..(t + 1) * exp_in_dim],
                    in_groups,
                );
            }
        }

        // Compute per-expert route offsets and size reusable intermediate buffer `[total_routes, inter_dim]`.
        self.route_offsets.clear();
        self.route_offsets.reserve(misses.len() + 1);
        let mut total_routes = 0usize;
        for m in misses {
            self.route_offsets.push(total_routes);
            total_routes += m.routes.len();
        }
        self.route_offsets.push(total_routes);
        let h_len = total_routes * inter_dim;
        if self.hidden_buf.len() < h_len {
            self.hidden_buf.resize(h_len, 0.0);
        }

        let x_f32 = &self.x_f32[..x_len];
        let x_perm = if use_avx512 {
            &self.x_perm[..x_len]
        } else {
            &[][..]
        };
        let route_offsets = &self.route_offsets[..=misses.len()];
        let hidden_ptr = self.hidden_buf.as_mut_ptr() as usize;

        // Pass 1: Parallel `gate_up_proj + ClippedSwiGlu` across `(expert, inter_dim_row)`.
        // Writes directly into nibble-lane-permuted layout when AVX-512 is active, eliminating a
        // separate permutation pass + barrier + intermediate copy!
        let total_gu_work = misses.len() * inter_dim;
        let gu_k_words = exp_in_dim.div_ceil(8);
        let gu_k_groups = exp_in_dim.div_ceil(128);
        let two_inter = 2 * inter_dim;

        let pass1 = |tid: usize, nt: usize| {
            let start = (total_gu_work * tid) / nt;
            let end = (total_gu_work * (tid + 1)) / nt;
            let mut wi = start;
            while wi < end {
                let mi = wi / inter_dim;
                let col_start = wi % inter_dim;
                let col_end = (col_start + (end - wi)).min(inter_dim);
                let miss = &misses[mi];
                let eid = miss.expert_id;
                let r0 = route_offsets[mi];

                for col in col_start..col_end {
                    let g_row = eid * two_inter + col;
                    let u_row = eid * two_inter + inter_dim + col;
                    let gate_pack_off = g_row * gu_k_words * 4;
                    let up_pack_off = u_row * gu_k_words * 4;
                    let gate_scale_off = g_row * gu_k_groups * 2;
                    let up_scale_off = u_row * gu_k_groups * 2;

                    let gate_p = &gu_packed[gate_pack_off..gate_pack_off + gu_k_words * 4];
                    let gate_s = &gu_scales[gate_scale_off..gate_scale_off + gu_k_groups * 2];
                    let up_p = &gu_packed[up_pack_off..up_pack_off + gu_k_words * 4];
                    let up_s = &gu_scales[up_scale_off..up_scale_off + gu_k_groups * 2];

                    // Direct nibble-permuted destination index (bijection on `0..inter_dim`).
                    let dst_col = if use_avx512 {
                        (col & !127) | ((col & 7) << 4) | ((col & 127) >> 3)
                    } else {
                        col
                    };

                    if use_avx512 && miss.routes.len() >= 2 {
                        let mut ri = 0usize;
                        while ri < miss.routes.len() {
                            let rem = miss.routes.len() - ri;
                            if rem >= 3 {
                                let take = rem.min(4);
                                let x0 = &x_perm[miss.routes[ri].0 * exp_in_dim..];
                                let x1 = &x_perm[miss.routes[ri + 1].0 * exp_in_dim..];
                                let x2 = &x_perm[miss.routes[ri + 2].0 * exp_in_dim..];
                                let x3 = &x_perm[miss.routes[ri + take - 1].0 * exp_in_dim..];
                                let ga =
                                    dot_int4_g128_fast4(x0, x1, x2, x3, gate_p, gate_s, in_groups);
                                let ua = dot_int4_g128_fast4(x0, x1, x2, x3, up_p, up_s, in_groups);
                                for k in 0..take {
                                    let g_c = if swiglu_limit > 0.0 {
                                        ga[k].min(swiglu_limit)
                                    } else {
                                        ga[k]
                                    };
                                    let u_c = if swiglu_limit > 0.0 {
                                        ua[k].clamp(-swiglu_limit, swiglu_limit)
                                    } else {
                                        ua[k]
                                    };
                                    let act = bf16::from_f32(silu_f32(g_c) * u_c).to_f32();
                                    // SAFETY: `(r0 + ri + k, dst_col)` is uniquely owned by `tid`.
                                    unsafe {
                                        *(hidden_ptr as *mut f32)
                                            .add((r0 + ri + k) * inter_dim + dst_col) = act;
                                    }
                                }
                                ri += take;
                            } else if rem == 2 {
                                let x0 = &x_perm[miss.routes[ri].0 * exp_in_dim..];
                                let x1 = &x_perm[miss.routes[ri + 1].0 * exp_in_dim..];
                                let ga = dot_int4_g128_fast2(x0, x1, gate_p, gate_s, in_groups);
                                let ua = dot_int4_g128_fast2(x0, x1, up_p, up_s, in_groups);
                                for k in 0..2 {
                                    let g_c = if swiglu_limit > 0.0 {
                                        ga[k].min(swiglu_limit)
                                    } else {
                                        ga[k]
                                    };
                                    let u_c = if swiglu_limit > 0.0 {
                                        ua[k].clamp(-swiglu_limit, swiglu_limit)
                                    } else {
                                        ua[k]
                                    };
                                    let act = bf16::from_f32(silu_f32(g_c) * u_c).to_f32();
                                    // SAFETY: `(r0 + ri + k, dst_col)` is uniquely owned by `tid`.
                                    unsafe {
                                        *(hidden_ptr as *mut f32)
                                            .add((r0 + ri + k) * inter_dim + dst_col) = act;
                                    }
                                }
                                ri += 2;
                            } else {
                                let tok = miss.routes[ri].0;
                                let xp = &x_perm[tok * exp_in_dim..(tok + 1) * exp_in_dim];
                                let g_acc = dot_int4_g128_fast(xp, gate_p, gate_s, in_groups);
                                let u_acc = dot_int4_g128_fast(xp, up_p, up_s, in_groups);
                                let g_c = if swiglu_limit > 0.0 {
                                    g_acc.min(swiglu_limit)
                                } else {
                                    g_acc
                                };
                                let u_c = if swiglu_limit > 0.0 {
                                    u_acc.clamp(-swiglu_limit, swiglu_limit)
                                } else {
                                    u_acc
                                };
                                let act = bf16::from_f32(silu_f32(g_c) * u_c).to_f32();
                                // SAFETY: `(r0 + ri, dst_col)` is uniquely owned by `tid`.
                                unsafe {
                                    *(hidden_ptr as *mut f32)
                                        .add((r0 + ri) * inter_dim + dst_col) = act;
                                }
                                ri += 1;
                            }
                        }
                    } else {
                        for (ri, &(tok, _)) in miss.routes.iter().enumerate() {
                            let (g_acc, u_acc) = if use_avx512 {
                                let xp = &x_perm[tok * exp_in_dim..(tok + 1) * exp_in_dim];
                                (
                                    dot_int4_g128_fast(xp, gate_p, gate_s, in_groups),
                                    dot_int4_g128_fast(xp, up_p, up_s, in_groups),
                                )
                            } else {
                                let xf = &x_f32[tok * exp_in_dim..(tok + 1) * exp_in_dim];
                                (
                                    dot_int4_g128_scalar(xf, gate_p, gate_s, exp_in_dim),
                                    dot_int4_g128_scalar(xf, up_p, up_s, exp_in_dim),
                                )
                            };
                            let g_c = if swiglu_limit > 0.0 {
                                g_acc.min(swiglu_limit)
                            } else {
                                g_acc
                            };
                            let u_c = if swiglu_limit > 0.0 {
                                u_acc.clamp(-swiglu_limit, swiglu_limit)
                            } else {
                                u_acc
                            };
                            let act = bf16::from_f32(silu_f32(g_c) * u_c).to_f32();
                            // SAFETY: `(r0 + ri, dst_col)` is uniquely owned by `tid`.
                            unsafe {
                                *(hidden_ptr as *mut f32).add((r0 + ri) * inter_dim + dst_col) =
                                    act;
                            }
                        }
                    }
                }
                wi += col_end - col_start;
            }
        };
        self.run_parallel(&pass1);

        // Pass 2: Parallel `down_proj + weighted accumulate` sharded contiguously across
        // `(expert, exp_in_dim_row)` so each core streams whole contiguous expert slabs from DDR5
        // (optimal hardware prefetcher & TLB locality), using reusable per-thread scratch buffers.
        let hidden_ro = &self.hidden_buf[..h_len];
        let total_dn_work = misses.len() * exp_in_dim;
        let dn_k_words = inter_dim.div_ceil(8);
        let dn_k_groups = inter_dim.div_ceil(128);
        let out_elems = n_toks * exp_in_dim;
        for tout in &mut self.thread_outs {
            if tout.len() < out_elems {
                tout.resize(out_elems, 0.0);
            }
            tout[..out_elems].fill(0.0);
        }
        let thread_ptrs: Vec<usize> = self
            .thread_outs
            .iter_mut()
            .map(|v| v.as_mut_ptr() as usize)
            .collect();

        let pass2 = |tid: usize, nt: usize| {
            let start = (total_dn_work * tid) / nt;
            let end = (total_dn_work * (tid + 1)) / nt;
            // SAFETY: `thread_ptrs[tid]` is exclusively owned by thread `tid`.
            let local_out =
                unsafe { std::slice::from_raw_parts_mut(thread_ptrs[tid] as *mut f32, out_elems) };
            let mut wi = start;
            while wi < end {
                let mi = wi / exp_in_dim;
                let col_start = wi % exp_in_dim;
                let col_end = (col_start + (end - wi)).min(exp_in_dim);
                let miss = &misses[mi];
                let eid = miss.expert_id;
                let r0 = route_offsets[mi];

                for col in col_start..col_end {
                    let row_id = eid * exp_in_dim + col;
                    let p_off = row_id * dn_k_words * 4;
                    let s_off = row_id * dn_k_groups * 2;
                    let w_p = &dn_packed[p_off..p_off + dn_k_words * 4];
                    let w_s = &dn_scales[s_off..s_off + dn_k_groups * 2];

                    if use_avx512 && miss.routes.len() >= 2 {
                        let mut ri = 0usize;
                        while ri < miss.routes.len() {
                            let rem = miss.routes.len() - ri;
                            if rem >= 3 {
                                let take = rem.min(4);
                                let h0 = &hidden_ro[(r0 + ri) * inter_dim..];
                                let h1 = &hidden_ro[(r0 + ri + 1) * inter_dim..];
                                let h2 = &hidden_ro[(r0 + ri + 2) * inter_dim..];
                                let h3 = &hidden_ro[(r0 + ri + take - 1) * inter_dim..];
                                let accs =
                                    dot_int4_g128_fast4(h0, h1, h2, h3, w_p, w_s, inter_groups);
                                for k in 0..take {
                                    let (tok, weight) = miss.routes[ri + k];
                                    local_out[tok * exp_in_dim + col] =
                                        weight.mul_add(accs[k], local_out[tok * exp_in_dim + col]);
                                }
                                ri += take;
                            } else if rem == 2 {
                                let h0 = &hidden_ro[(r0 + ri) * inter_dim..];
                                let h1 = &hidden_ro[(r0 + ri + 1) * inter_dim..];
                                let accs = dot_int4_g128_fast2(h0, h1, w_p, w_s, inter_groups);
                                for k in 0..2 {
                                    let (tok, weight) = miss.routes[ri + k];
                                    local_out[tok * exp_in_dim + col] =
                                        weight.mul_add(accs[k], local_out[tok * exp_in_dim + col]);
                                }
                                ri += 2;
                            } else {
                                let (tok, weight) = miss.routes[ri];
                                let hp =
                                    &hidden_ro[(r0 + ri) * inter_dim..(r0 + ri + 1) * inter_dim];
                                let v = dot_int4_g128_fast(hp, w_p, w_s, inter_groups);
                                local_out[tok * exp_in_dim + col] =
                                    weight.mul_add(v, local_out[tok * exp_in_dim + col]);
                                ri += 1;
                            }
                        }
                    } else {
                        for (ri, &(tok, weight)) in miss.routes.iter().enumerate() {
                            let v = if use_avx512 {
                                let hp =
                                    &hidden_ro[(r0 + ri) * inter_dim..(r0 + ri + 1) * inter_dim];
                                dot_int4_g128_fast(hp, w_p, w_s, inter_groups)
                            } else {
                                let hf =
                                    &hidden_ro[(r0 + ri) * inter_dim..(r0 + ri + 1) * inter_dim];
                                dot_int4_g128_scalar(hf, w_p, w_s, inter_dim)
                            };
                            local_out[tok * exp_in_dim + col] =
                                weight.mul_add(v, local_out[tok * exp_in_dim + col]);
                        }
                    }
                }
                wi += col_end - col_start;
            }
        };
        self.run_parallel(&pass2);

        for idx in 0..out_elems {
            let mut sum = 0.0_f32;
            for tout in &self.thread_outs {
                sum += tout[idx];
            }
            let bits = bf16::from_f32(sum).to_le_bytes();
            out_bf16[idx * 2] = bits[0];
            out_bf16[idx * 2 + 1] = bits[1];
        }
    }
}

impl Drop for Hy41CpuInt4MoePool {
    fn drop(&mut self) {
        if self.workers.is_empty() {
            return;
        }
        self.slot.shutdown.store(true, Ordering::Release);
        self.slot.start_barrier.wait(0);
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}

fn worker_loop(tid: usize, num_threads: usize, slot: &JobSlot) {
    if pin_workers_enabled() {
        pin_t16_worker(tid, num_threads);
    }
    loop {
        slot.start_barrier.wait(4_000);
        if slot.shutdown.load(Ordering::Acquire) {
            return;
        }
        // SAFETY: `start_barrier` establishes happens-before with main writing `job`; `end_barrier`
        // guarantees main does not clear `job` or drop the closure before we finish.
        let parts = unsafe { *slot.job.get() };
        if let Some(p) = parts {
            let f: &(dyn Fn(usize, usize) + Sync) = unsafe { std::mem::transmute(p) };
            if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(tid, num_threads)))
                .is_err()
            {
                slot.worker_panicked.store(true, Ordering::Release);
            }
        }
        slot.end_barrier.wait(2_000);
    }
}

#[inline]
fn read_bf16_fast(bytes: &[u8], idx: usize) -> f32 {
    let off = idx * 2;
    f32::from_bits(u32::from(u16::from_le_bytes([bytes[off], bytes[off + 1]])) << 16)
}

#[inline]
fn is_avx512_usable() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx512f")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Reorders `[groups, 128]` into `[groups, 8, 16]` so nibble position `j in 0..8` across the 16
/// `u32` words of a 128-element group is contiguous for a single `_mm512_loadu_ps` + FMA.
#[inline]
fn permute_g128_input(src: &[f32], dst: &mut [f32], groups: usize) {
    for g in 0..groups {
        let sb = g * 128;
        let db = g * 128;
        for j in 0..8 {
            for w in 0..16 {
                dst[db + j * 16 + w] = src[sb + w * 8 + j];
            }
        }
    }
}

#[inline]
fn dot_int4_g128_fast(x_perm: &[f32], w_packed: &[u8], w_scales: &[u8], groups: usize) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: caller verified `is_avx512_usable()` and `groups * 128` bounds.
        unsafe { dot_int4_g128_avx512(x_perm, w_packed, w_scales, groups) }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (x_perm, w_packed, w_scales, groups);
        unreachable!("is_avx512_usable is false on non-x86_64")
    }
}

#[inline]
fn dot_int4_g128_fast2(
    x0: &[f32],
    x1: &[f32],
    w_packed: &[u8],
    w_scales: &[u8],
    groups: usize,
) -> [f32; 2] {
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: caller verified `is_avx512_usable()` and `groups * 128` bounds.
        unsafe { dot_int4_g128_avx512_batch2(x0, x1, w_packed, w_scales, groups) }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (x0, x1, w_packed, w_scales, groups);
        unreachable!("is_avx512_usable is false on non-x86_64")
    }
}

#[inline]
fn dot_int4_g128_fast4(
    x0: &[f32],
    x1: &[f32],
    x2: &[f32],
    x3: &[f32],
    w_packed: &[u8],
    w_scales: &[u8],
    groups: usize,
) -> [f32; 4] {
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: caller verified `is_avx512_usable()` and `groups * 128` bounds.
        unsafe { dot_int4_g128_avx512_batch4(x0, x1, x2, x3, w_packed, w_scales, groups) }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (x0, x1, x2, x3, w_packed, w_scales, groups);
        unreachable!("is_avx512_usable is false on non-x86_64")
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dot_int4_g128_avx512(
    x_perm: &[f32],
    w_packed: &[u8],
    w_scales: &[u8],
    groups: usize,
) -> f32 {
    use std::arch::x86_64::{
        _MM_HINT_T0, _mm_prefetch, _mm512_add_ps, _mm512_and_si512, _mm512_cvtepi32_ps,
        _mm512_fmadd_ps, _mm512_loadu_ps, _mm512_loadu_si512, _mm512_mul_ps, _mm512_reduce_add_ps,
        _mm512_set1_epi32, _mm512_set1_ps, _mm512_setzero_ps, _mm512_srli_epi32, _mm512_sub_epi32,
    };

    let mask_f = _mm512_set1_epi32(0xF);
    let zp8 = _mm512_set1_epi32(8);
    let mut row_acc = _mm512_setzero_ps();
    let xp_ptr = x_perm.as_ptr();
    let wp_ptr = w_packed.as_ptr();

    for g in 0..groups {
        let sc = read_bf16_fast(w_scales, g);
        // SAFETY: `g * 64` is within `groups * 64 == w_packed.len()`, `g * 128` within `x_perm.len()`.
        unsafe {
            if g + 2 < groups {
                _mm_prefetch(wp_ptr.add((g + 2) * 64).cast(), _MM_HINT_T0);
            }
            let p0 = _mm512_loadu_si512(wp_ptr.add(g * 64).cast());
            let xb = xp_ptr.add(g * 128);

            // 4 independent accumulator chains break FMA latency on dual-512b Zen 5 pipelines!
            let p1 = _mm512_srli_epi32(p0, 4);
            let p2 = _mm512_srli_epi32(p0, 8);
            let p3 = _mm512_srli_epi32(p0, 12);
            let q0 = _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_and_si512(p0, mask_f), zp8));
            let q1 = _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_and_si512(p1, mask_f), zp8));
            let q2 = _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_and_si512(p2, mask_f), zp8));
            let q3 = _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_and_si512(p3, mask_f), zp8));
            let mut a0 = _mm512_mul_ps(q0, _mm512_loadu_ps(xb));
            let mut a1 = _mm512_mul_ps(q1, _mm512_loadu_ps(xb.add(16)));
            let mut a2 = _mm512_mul_ps(q2, _mm512_loadu_ps(xb.add(32)));
            let mut a3 = _mm512_mul_ps(q3, _mm512_loadu_ps(xb.add(48)));

            let p4 = _mm512_srli_epi32(p0, 16);
            let p5 = _mm512_srli_epi32(p0, 20);
            let p6 = _mm512_srli_epi32(p0, 24);
            let p7 = _mm512_srli_epi32(p0, 28);
            let q4 = _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_and_si512(p4, mask_f), zp8));
            let q5 = _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_and_si512(p5, mask_f), zp8));
            let q6 = _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_and_si512(p6, mask_f), zp8));
            let q7 = _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_and_si512(p7, mask_f), zp8));
            a0 = _mm512_fmadd_ps(q4, _mm512_loadu_ps(xb.add(64)), a0);
            a1 = _mm512_fmadd_ps(q5, _mm512_loadu_ps(xb.add(80)), a1);
            a2 = _mm512_fmadd_ps(q6, _mm512_loadu_ps(xb.add(96)), a2);
            a3 = _mm512_fmadd_ps(q7, _mm512_loadu_ps(xb.add(112)), a3);

            let g_sum = _mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3));
            row_acc = _mm512_fmadd_ps(g_sum, _mm512_set1_ps(sc), row_acc);
        }
    }
    _mm512_reduce_add_ps(row_acc)
}

/// Evaluates 2 tokens against the SAME INT4-G128 weight row with a single DDR5 weight load and
/// single nibble dequantization (2× less weight bandwidth & dequant overhead on DFly2.1 verify!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dot_int4_g128_avx512_batch2(
    x0: &[f32],
    x1: &[f32],
    w_packed: &[u8],
    w_scales: &[u8],
    groups: usize,
) -> [f32; 2] {
    use std::arch::x86_64::{
        _MM_HINT_T0, _mm_prefetch, _mm512_and_si512, _mm512_cvtepi32_ps, _mm512_fmadd_ps,
        _mm512_loadu_ps, _mm512_loadu_si512, _mm512_reduce_add_ps, _mm512_set1_epi32,
        _mm512_set1_ps, _mm512_setzero_ps, _mm512_srli_epi32, _mm512_sub_epi32,
    };

    let mask_f = _mm512_set1_epi32(0xF);
    let zp8 = _mm512_set1_epi32(8);
    let mut r0 = _mm512_setzero_ps();
    let mut r1 = _mm512_setzero_ps();
    let p_x0 = x0.as_ptr();
    let p_x1 = x1.as_ptr();
    let wp_ptr = w_packed.as_ptr();

    for g in 0..groups {
        let sc = _mm512_set1_ps(read_bf16_fast(w_scales, g));
        // SAFETY: caller ensures `groups * 128` elements in `x0..x1` and `groups * 64` in `w_packed`.
        unsafe {
            if g + 2 < groups {
                _mm_prefetch(wp_ptr.add((g + 2) * 64).cast(), _MM_HINT_T0);
            }
            let mut packed = _mm512_loadu_si512(wp_ptr.add(g * 64).cast());
            let mut g0 = _mm512_setzero_ps();
            let mut g1 = _mm512_setzero_ps();
            let base = g * 128;
            for j in 0..8 {
                let q = _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_and_si512(packed, mask_f), zp8));
                let off = base + j * 16;
                g0 = _mm512_fmadd_ps(q, _mm512_loadu_ps(p_x0.add(off)), g0);
                g1 = _mm512_fmadd_ps(q, _mm512_loadu_ps(p_x1.add(off)), g1);
                packed = _mm512_srli_epi32(packed, 4);
            }
            r0 = _mm512_fmadd_ps(g0, sc, r0);
            r1 = _mm512_fmadd_ps(g1, sc, r1);
        }
    }
    [_mm512_reduce_add_ps(r0), _mm512_reduce_add_ps(r1)]
}

/// Evaluates 4 tokens against the SAME INT4-G128 weight row with a single DDR5 weight load and
/// single nibble dequantization (4× less weight bandwidth & dequant overhead on prefill/verify!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dot_int4_g128_avx512_batch4(
    x0: &[f32],
    x1: &[f32],
    x2: &[f32],
    x3: &[f32],
    w_packed: &[u8],
    w_scales: &[u8],
    groups: usize,
) -> [f32; 4] {
    use std::arch::x86_64::{
        _MM_HINT_T0, _mm_prefetch, _mm512_and_si512, _mm512_cvtepi32_ps, _mm512_fmadd_ps,
        _mm512_loadu_ps, _mm512_loadu_si512, _mm512_reduce_add_ps, _mm512_set1_epi32,
        _mm512_set1_ps, _mm512_setzero_ps, _mm512_srli_epi32, _mm512_sub_epi32,
    };

    let mask_f = _mm512_set1_epi32(0xF);
    let zp8 = _mm512_set1_epi32(8);
    let mut r0 = _mm512_setzero_ps();
    let mut r1 = _mm512_setzero_ps();
    let mut r2 = _mm512_setzero_ps();
    let mut r3 = _mm512_setzero_ps();
    let p_x0 = x0.as_ptr();
    let p_x1 = x1.as_ptr();
    let p_x2 = x2.as_ptr();
    let p_x3 = x3.as_ptr();
    let wp_ptr = w_packed.as_ptr();

    for g in 0..groups {
        let sc = _mm512_set1_ps(read_bf16_fast(w_scales, g));
        // SAFETY: caller ensures `groups * 128` elements in `x0..x3` and `groups * 64` in `w_packed`.
        unsafe {
            if g + 2 < groups {
                _mm_prefetch(wp_ptr.add((g + 2) * 64).cast(), _MM_HINT_T0);
            }
            let mut packed = _mm512_loadu_si512(wp_ptr.add(g * 64).cast());
            let mut g0 = _mm512_setzero_ps();
            let mut g1 = _mm512_setzero_ps();
            let mut g2 = _mm512_setzero_ps();
            let mut g3 = _mm512_setzero_ps();
            let base = g * 128;
            for j in 0..8 {
                let q = _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_and_si512(packed, mask_f), zp8));
                let off = base + j * 16;
                g0 = _mm512_fmadd_ps(q, _mm512_loadu_ps(p_x0.add(off)), g0);
                g1 = _mm512_fmadd_ps(q, _mm512_loadu_ps(p_x1.add(off)), g1);
                g2 = _mm512_fmadd_ps(q, _mm512_loadu_ps(p_x2.add(off)), g2);
                g3 = _mm512_fmadd_ps(q, _mm512_loadu_ps(p_x3.add(off)), g3);
                packed = _mm512_srli_epi32(packed, 4);
            }
            r0 = _mm512_fmadd_ps(g0, sc, r0);
            r1 = _mm512_fmadd_ps(g1, sc, r1);
            r2 = _mm512_fmadd_ps(g2, sc, r2);
            r3 = _mm512_fmadd_ps(g3, sc, r3);
        }
    }
    [
        _mm512_reduce_add_ps(r0),
        _mm512_reduce_add_ps(r1),
        _mm512_reduce_add_ps(r2),
        _mm512_reduce_add_ps(r3),
    ]
}

#[inline]
fn dot_int4_g128_scalar(x: &[f32], w_packed: &[u8], w_scales: &[u8], in_dim: usize) -> f32 {
    let k_words = in_dim.div_ceil(8);
    let mut acc = 0.0_f32;
    for w_idx in 0..k_words {
        let word = read_u32_at(w_packed, w_idx);
        let sc = read_bf16_at(w_scales, w_idx >> 4);
        let k0 = w_idx << 3;
        let mut w_acc = 0.0_f32;
        for j in 0..8 {
            let kk = k0 + j;
            if kk < in_dim {
                let qv = ((word >> (j * 4)) & 0xF) as f32 - 8.0;
                w_acc = x[kk].mul_add(qv, w_acc);
            }
        }
        acc = w_acc.mul_add(sc, acc);
    }
    acc
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decoder_engine::hy41_cpu::write_bf16_at;

    #[test]
    fn cpu_pool_int4_g128_matches_scalar_reference() {
        let exp_in = 256;
        let inter = 128;
        // 5 tokens exercises BOTH `dot_int4_g128_avx512_batch4` (4 tokens) and the tail-1 path!
        let n_toks = 5;
        let n_exp = 2;
        let mut x = vec![0u8; n_toks * exp_in * 2];
        for i in 0..n_toks * exp_in {
            let v = ((i as f32 * 0.137).sin()) * 0.5;
            write_bf16_at(&mut x, i, v);
        }
        let gu_words = exp_in / 8;
        let gu_groups = exp_in / 128;
        let mut gu_p = vec![0u8; n_exp * 2 * inter * gu_words * 4];
        for (i, b) in gu_p.iter_mut().enumerate() {
            *b = ((i * 37 + 13) & 0xFF) as u8;
        }
        let mut gu_s = vec![0u8; n_exp * 2 * inter * gu_groups * 2];
        for i in 0..n_exp * 2 * inter * gu_groups {
            write_bf16_at(&mut gu_s, i, 0.02 + (i % 7) as f32 * 0.005);
        }
        let dn_words = inter / 8;
        let dn_groups = inter / 128;
        let mut dn_p = vec![0u8; n_exp * exp_in * dn_words * 4];
        for (i, b) in dn_p.iter_mut().enumerate() {
            *b = ((i * 53 + 29) & 0xFF) as u8;
        }
        let mut dn_s = vec![0u8; n_exp * exp_in * dn_groups * 2];
        for i in 0..n_exp * exp_in * dn_groups {
            write_bf16_at(&mut dn_s, i, 0.015 + (i % 5) as f32 * 0.004);
        }

        let w0 = [0.6_f32, 0.25, 0.55, 0.80, 0.35];
        let w1 = [0.4_f32, 0.75, 0.45, 0.20, 0.65];
        let misses = vec![
            CpuMissExpert {
                expert_id: 0,
                routes: (0..n_toks).map(|t| (t, w0[t])).collect(),
            },
            CpuMissExpert {
                expert_id: 1,
                routes: (0..n_toks).map(|t| (t, w1[t])).collect(),
            },
        ];
        let mut pool = Hy41CpuInt4MoePool::new();
        let mut got = vec![0u8; n_toks * exp_in * 2];
        pool.eval_misses(
            &x, &gu_p, &gu_s, &dn_p, &dn_s, &misses, &mut got, n_toks, exp_in, inter, 10.0,
        );

        let topk_ids: Vec<u8> = (0..n_toks)
            .flat_map(|_| [0u32, 1])
            .flat_map(u32::to_le_bytes)
            .collect();
        let topk_wts: Vec<u8> = (0..n_toks)
            .flat_map(|t| [w0[t], w1[t]])
            .flat_map(f32::to_le_bytes)
            .collect();
        let mut exp_h = vec![0u8; n_toks * 2 * inter * 2];
        let mut ref_out = vec![0u8; n_toks * exp_in * 2];
        super::super::hy41_cpu::moe_int4_g128_gate_up_swiglu_bf16_cpu(
            &x, &gu_p, &gu_s, &topk_ids, &mut exp_h, n_toks, 2, exp_in, inter, n_exp, 10.0,
        );
        super::super::hy41_cpu::moe_int4_g128_down_combine_bf16_cpu(
            &exp_h,
            &dn_p,
            &dn_s,
            &topk_ids,
            &topk_wts,
            &mut ref_out,
            n_toks,
            2,
            exp_in,
            inter,
            n_exp,
        );
        let max_err = (0..n_toks * exp_in)
            .map(|i| (read_bf16_at(&got, i) - read_bf16_at(&ref_out, i)).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_err <= 2e-2,
            "AVX-512 INT4-G128 CPU miss pool mismatch vs scalar reference: max_err={max_err}"
        );
    }

    #[test]
    fn cpu_pool_32_thread_barrier_stress() {
        let mut pool = Hy41CpuInt4MoePool::with_threads(32);
        let exp_in = 128;
        let inter = 128;
        let x = vec![0u8; exp_in * 2];
        let gu_p = vec![0x88u8; 2 * inter * (exp_in / 8) * 4];
        let gu_s = vec![0u8; 2 * inter * 2];
        let dn_p = vec![0x88u8; exp_in * (inter / 8) * 4];
        let dn_s = vec![0u8; exp_in * 2];
        let mut out = vec![0u8; exp_in * 2];
        for iter in 0..200 {
            let misses = vec![CpuMissExpert {
                expert_id: 0,
                routes: vec![(0, 1.0)],
            }];
            pool.eval_misses(
                &x, &gu_p, &gu_s, &dn_p, &dn_s, &misses, &mut out, 1, exp_in, inter, 10.0,
            );
            assert!(
                read_bf16_at(&out, iter % exp_in).is_finite(),
                "non-finite output at iter {iter}"
            );
        }
    }
}
