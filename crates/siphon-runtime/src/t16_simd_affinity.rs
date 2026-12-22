//! Linux CCD / L3-domain-spread CPU thread affinity for [`crate::t16_simd::T16CpuPool`].
//!
//! On multi-CCD CPUs such as AMD Ryzen 9 9950X3D (2 CCDs: cores 0–7 on L3#0 + cores 8–15 on
//! L3#1, SMT siblings 16–31), block-partitioning worker threads evenly across L3 domains
//! (contiguous `tid` ranges per CCD, physical cores first) saturates both CCD->DDR5 Infinity
//! Fabric links while preserving L3 spatial locality and avoiding cross-CCD cache-line false
//! sharing or SMT AVX-512 pipe collisions.

#[cfg(target_os = "linux")]
use std::cell::Cell;
#[cfg(any(target_os = "linux", test))]
use std::collections::{BTreeMap, BTreeSet};
#[cfg(target_os = "linux")]
use std::sync::OnceLock;

#[cfg(target_os = "linux")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PinMode {
    Disabled,
    /// Block-partitioned across L3/CCD domains: each CCD gets a contiguous block of `tid`s
    /// (`num_threads / n_ccds` physical cores per CCD), balancing both CCDs' DDR5 bandwidth
    /// while eliminating cross-CCD false sharing on adjacent worker tiles.
    CcdBlock,
    /// Round-robin interleaved across L3/CCD domains (`0, 8, 1, 9, ...`).
    CcdInterleave,
    /// Linear physical-core order (`0, 1, 2, ..., 15, ...`).
    Linear,
}

#[cfg(target_os = "linux")]
fn pin_mode() -> PinMode {
    static MODE: OnceLock<PinMode> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("SIPHON_T16_PIN") {
        Ok(raw) => match raw.trim().to_ascii_lowercase().as_str() {
            "0" | "off" | "false" | "no" | "none" => PinMode::Disabled,
            "interleave" | "rr" => PinMode::CcdInterleave,
            "linear" | "phys" => PinMode::Linear,
            _ => PinMode::CcdBlock,
        },
        Err(_) => PinMode::CcdBlock,
    })
}

/// Parses a Linux sysfs CPU list string such as `"0-7,16-23"` or `"0,16"` into sorted CPU IDs.
#[cfg(any(target_os = "linux", test))]
fn parse_cpu_list(raw: &str) -> Vec<usize> {
    let mut out = Vec::new();
    for part in raw.trim().split(',') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        if let Some((a_s, b_s)) = p.split_once('-') {
            if let (Ok(a), Ok(b)) = (a_s.trim().parse::<usize>(), b_s.trim().parse::<usize>())
                && a <= b
            {
                out.extend(a..=b);
            }
        } else if let Ok(v) = p.parse::<usize>() {
            out.push(v);
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

/// Splits each L3 group into `(physical_cores, smt_siblings)`.
#[cfg(any(target_os = "linux", test))]
fn split_l3_phys_smt(
    l3_groups: &BTreeMap<Vec<usize>, Vec<usize>>,
    primary_cpus: &BTreeSet<usize>,
) -> (Vec<Vec<usize>>, Vec<Vec<usize>>) {
    let mut phys_per_group: Vec<Vec<usize>> = Vec::with_capacity(l3_groups.len());
    let mut smt_per_group: Vec<Vec<usize>> = Vec::with_capacity(l3_groups.len());
    for cpus in l3_groups.values() {
        let mut phys = Vec::new();
        let mut smt = Vec::new();
        for &c in cpus {
            if primary_cpus.contains(&c) {
                phys.push(c);
            } else {
                smt.push(c);
            }
        }
        phys_per_group.push(phys);
        smt_per_group.push(smt);
    }
    (phys_per_group, smt_per_group)
}

/// Builds a block-partitioned CCD-spread CPU assignment for `num_threads` workers: splits
/// `num_threads` evenly across L3/CCD groups, assigning each CCD a contiguous range of `tid`s
/// on its physical cores (and spilling to SMT siblings only if `num_threads > physical_cores`).
#[cfg(any(target_os = "linux", test))]
fn build_ccd_block_order(
    l3_groups: &BTreeMap<Vec<usize>, Vec<usize>>,
    primary_cpus: &BTreeSet<usize>,
    num_threads: usize,
) -> Vec<usize> {
    let (phys_per_group, smt_per_group) = split_l3_phys_smt(l3_groups, primary_cpus);
    let n_groups = phys_per_group.len();
    if n_groups == 0 || num_threads == 0 {
        return Vec::new();
    }
    let total_phys: usize = phys_per_group.iter().map(Vec::len).sum();
    let base = num_threads / n_groups;
    let rem = num_threads % n_groups;
    let mut order = Vec::with_capacity(num_threads);
    for g in 0..n_groups {
        let want = base + usize::from(g < rem);
        let phys = &phys_per_group[g];
        let smt = &smt_per_group[g];
        let take_phys = want.min(phys.len());
        order.extend_from_slice(&phys[..take_phys]);
        let need_more = want - take_phys;
        if need_more > 0 && num_threads > total_phys {
            order.extend_from_slice(&smt[..need_more.min(smt.len())]);
        }
    }
    // If asymmetric L3 groups left any unassigned slots, fill remaining physical then SMT CPUs.
    if order.len() < num_threads {
        for phys in &phys_per_group {
            for &c in phys {
                if order.len() >= num_threads {
                    break;
                }
                if !order.contains(&c) {
                    order.push(c);
                }
            }
        }
        for smt in &smt_per_group {
            for &c in smt {
                if order.len() >= num_threads {
                    break;
                }
                if !order.contains(&c) {
                    order.push(c);
                }
            }
        }
    }
    order
}

/// Builds a round-robin physical-core-first, L3/CCD-interleaved CPU ordering.
#[cfg(any(target_os = "linux", test))]
fn build_ccd_interleave_order(
    l3_groups: &BTreeMap<Vec<usize>, Vec<usize>>,
    primary_cpus: &BTreeSet<usize>,
) -> Vec<usize> {
    let (phys_per_group, smt_per_group) = split_l3_phys_smt(l3_groups, primary_cpus);
    let mut order = Vec::new();
    let max_phys = phys_per_group.iter().map(Vec::len).max().unwrap_or(0);
    for idx in 0..max_phys {
        for grp in &phys_per_group {
            if let Some(&cpu) = grp.get(idx) {
                order.push(cpu);
            }
        }
    }
    let max_smt = smt_per_group.iter().map(Vec::len).max().unwrap_or(0);
    for idx in 0..max_smt {
        for grp in &smt_per_group {
            if let Some(&cpu) = grp.get(idx) {
                order.push(cpu);
            }
        }
    }
    order
}

#[cfg(target_os = "linux")]
struct LinuxCpuTopology {
    cpus: Vec<usize>,
    primary_cpus: BTreeSet<usize>,
    l3_groups: BTreeMap<Vec<usize>, Vec<usize>>,
}

#[cfg(target_os = "linux")]
fn cached_topology() -> &'static LinuxCpuTopology {
    static TOPO: OnceLock<LinuxCpuTopology> = OnceLock::new();
    TOPO.get_or_init(|| {
        let online = std::fs::read_to_string("/sys/devices/system/cpu/online")
            .map(|s| parse_cpu_list(&s))
            .unwrap_or_default();
        let cpus: Vec<usize> = if online.is_empty() {
            let n = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
            (0..n).collect()
        } else {
            online
        };
        let mut primary_cpus = BTreeSet::new();
        let mut l3_groups: BTreeMap<Vec<usize>, Vec<usize>> = BTreeMap::new();
        for &cpu in &cpus {
            let sib_path =
                format!("/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list");
            let first = std::fs::read_to_string(&sib_path)
                .ok()
                .and_then(|s| parse_cpu_list(&s).into_iter().next())
                .unwrap_or(cpu);
            primary_cpus.insert(first);

            let l3_path = format!("/sys/devices/system/cpu/cpu{cpu}/cache/index3/shared_cpu_list");
            let key = std::fs::read_to_string(&l3_path)
                .ok()
                .map(|s| parse_cpu_list(&s))
                .filter(|v| !v.is_empty())
                .unwrap_or_else(|| vec![0]);
            l3_groups.entry(key).or_default().push(cpu);
        }
        LinuxCpuTopology {
            cpus,
            primary_cpus,
            l3_groups,
        }
    })
}

#[cfg(target_os = "linux")]
fn cpu_for_worker(tid: usize, num_threads: usize) -> Option<usize> {
    let mode = pin_mode();
    if mode == PinMode::Disabled {
        return None;
    }
    let topo = cached_topology();
    let order = match mode {
        PinMode::Disabled => return None,
        PinMode::CcdBlock => {
            build_ccd_block_order(&topo.l3_groups, &topo.primary_cpus, num_threads.max(1))
        }
        PinMode::CcdInterleave => build_ccd_interleave_order(&topo.l3_groups, &topo.primary_cpus),
        PinMode::Linear => {
            let mut v: Vec<usize> = topo
                .cpus
                .iter()
                .copied()
                .filter(|c| topo.primary_cpus.contains(c))
                .collect();
            v.extend(
                topo.cpus
                    .iter()
                    .copied()
                    .filter(|c| !topo.primary_cpus.contains(c)),
            );
            v
        }
    };
    order.get(tid % order.len().max(1)).copied()
}

#[cfg(target_os = "linux")]
unsafe extern "C" {
    fn sched_setaffinity(pid: i32, cpusetsize: usize, mask: *const usize) -> i32;
}

/// Pins the current OS thread to a single logical `cpu_id` on Linux (best-effort no-op on failure
/// or non-Linux platforms).
#[cfg(target_os = "linux")]
fn pin_current_thread_to_cpu(cpu_id: usize) {
    const BITS_PER_WORD: usize = usize::BITS as usize;
    const MAX_WORDS: usize = 16; // up to 1024 logical CPUs on 64-bit Linux
    let word = cpu_id / BITS_PER_WORD;
    if word >= MAX_WORDS {
        return;
    }
    let mut mask = [0usize; MAX_WORDS];
    mask[word] = 1usize << (cpu_id % BITS_PER_WORD);
    // SAFETY: `pid == 0` targets the calling thread; `mask` is a valid `cpu_set_t`-compatible
    // bitmask of size `size_of_val(&mask)` bytes.
    let _ = unsafe { sched_setaffinity(0, size_of_val(&mask), mask.as_ptr()) };
}

/// Pins worker thread `tid` (`0..num_threads`) to its CCD-balanced physical core on Linux.
#[inline]
pub(crate) fn pin_t16_worker(tid: usize, num_threads: usize) {
    #[cfg(target_os = "linux")]
    if let Some(cpu_id) = cpu_for_worker(tid, num_threads) {
        pin_current_thread_to_cpu(cpu_id);
    }
    #[cfg(not(target_os = "linux"))]
    let _ = (tid, num_threads);
}

/// Pins the calling thread (worker `0`) ONCE per thread on Linux so it never collides with
/// background workers `1..num_threads` on a physical core.
#[inline]
pub(crate) fn ensure_t16_caller_pinned(num_threads: usize) {
    #[cfg(target_os = "linux")]
    {
        thread_local! {
            static CALLER_PINNED: Cell<bool> = const { Cell::new(false) };
        }
        CALLER_PINNED.with(|flag| {
            if !flag.get() {
                flag.set(true);
                pin_t16_worker(0, num_threads);
            }
        });
    }
    #[cfg(not(target_os = "linux"))]
    let _ = num_threads;
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{BTreeMap, BTreeSet};

    #[test]
    fn ccd_block_and_interleave_orders_match_9950x3d_topology() {
        let mut l3_groups = BTreeMap::new();
        let g0 = parse_cpu_list("0-7,16-23");
        let g1 = parse_cpu_list("8-15,24-31");
        l3_groups.insert(g0.clone(), g0);
        l3_groups.insert(g1.clone(), g1);
        let primary: BTreeSet<usize> = (0..16).collect();

        assert_eq!(
            build_ccd_block_order(&l3_groups, &primary, 8),
            vec![0, 1, 2, 3, 8, 9, 10, 11]
        );
        assert_eq!(
            build_ccd_block_order(&l3_groups, &primary, 12),
            vec![0, 1, 2, 3, 4, 5, 8, 9, 10, 11, 12, 13]
        );
        assert_eq!(
            build_ccd_block_order(&l3_groups, &primary, 16),
            vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
        );
        let rr = build_ccd_interleave_order(&l3_groups, &primary);
        assert_eq!(
            &rr[..16],
            &[0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15]
        );
    }
}
