//! Tier 3 dynamic `libibverbs` RDMA transport for multi-machine pipeline and tensor parallelism.
//!
//! Zero link-time RDMA dependencies: `libibverbs` is loaded dynamically at runtime via
//! `libloading`:
//! - **Linux** (InfiniBand / RoCEv2, e.g. DGX Spark 200 GbE ConnectX-7): `libibverbs.so.1`,
//!   falling back to `libibverbs.so`.
//! - **macOS 26.2+** (Apple Silicon Thunderbolt 5 RDMA / `rdma-core`): `/usr/lib/librdma.dylib`
//!   (Apple's umbrella RDMA library re-exporting `libibverbs`), `/usr/lib/rdma/libibverbs.dylib`,
//!   `libibverbs.dylib`, `/usr/lib/libibverbs.dylib`, `/opt/homebrew/lib/libibverbs.dylib`, and
//!   `/usr/local/lib/libibverbs.dylib`.
//!
//! Hosts without `libibverbs` or without active RDMA HCAs build cleanly and gracefully fall back
//! to [`TcpStageTransport`] when `--pp-transport auto` is selected.
//!
//! # Architecture
//!
//! - [`IbvApi`]: process-wide dynamic `libibverbs` ABI resolver (`OnceLock`-cached).
//! - [`probe_rdma_devices`]: safe discovery of local RDMA HCAs, ports, link layers, and GIDs.
//! - [`RdmaLink`]: Reliable Connected (RC) Queue Pair with page-aligned TX/RX Memory Region
//!   slabs, separate Send/Recv Completion Queues, out-of-band [`RdmaQpInfo`] bootstrap, and
//!   spin-polled one-sided `RDMA_WRITE_WITH_IMM` (`<5 µs` inter-stage latency).
//! - [`RdmaStageTransport`]: implements [`StageTransport`], keeping control RPCs (`Hello`,
//!   `ResetSlot`, `SaveSnapshot`, `RestoreSnapshot`, `EvictSnapshot`, `Shutdown`) on the control
//!   `TCP_NODELAY` stream while moving hidden activation slabs over [`RdmaLink`].
//! - [`RdmaAllReduce`]: 2-node direct swap-and-sum + `N > 2` ring reduce-scatter/all-gather BF16
//!   AllReduce helper over `RDMA_WRITE_WITH_IMM` with race-free 2-slot ping-pong buffering.

use std::{
    alloc::{Layout, alloc_zeroed, dealloc},
    ffi::{CStr, c_char, c_int, c_uint, c_void},
    fmt,
    net::{TcpListener, TcpStream, ToSocketAddrs},
    ptr::{self, NonNull},
    str::FromStr,
    sync::{Arc, OnceLock},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use anyhow::{Context as _, Result, anyhow, bail, ensure};
use laminar_runtime::cpu_rust::{bf16_to_f32, f32_to_bf16};
use libloading::Library;

use crate::decoder_engine::{
    DecoderBackend, StageInput,
    transport::{
        ActivationWireFormat, ByteReader, Opcode, OwnedKvAddressing, StageForwardInput,
        StageForwardOutput, StageHandshake, StageTransport, StageWorkerState, TcpStageTransport,
        decode_forward_input, decode_forward_output, encode_forward_input, encode_forward_output,
        quantize_bf16_to_fp8_e4m3_rows, read_frame_or_eof, read_ok_response, write_frame,
        write_u32, write_u64,
    },
};

/// Default per-direction registered RDMA MR slab size (16 MiB TX + 16 MiB RX = 32 MiB total).
///
/// Overridable via `SIPHON_RDMA_SLAB_BYTES` (must be `>= 4096` and a multiple of 4096).
pub const DEFAULT_RDMA_SLAB_BYTES: usize = 16 * 1024 * 1024;

/// Number of pre-posted empty Receive WRs kept on each RC QP for incoming `RDMA_WRITE_WITH_IMM`.
const RECV_WR_DEPTH: usize = 16;

/// Completion Queue depth (entries).
const CQ_DEPTH: c_int = 64;

/// Default timeout for RDMA CQ spin-wait completions.
const RDMA_POLL_TIMEOUT: Duration = Duration::from_secs(30);

/// Number of tight CPU spin iterations before yielding during CQ polling.
const CQ_SPIN_YIELD_ITERS: u32 = 4096;

/// `ForwardChunkRdma` wire tag for hidden activations delivered via RDMA MR.
const WIRE_INPUT_RDMA_HIDDEN: u8 = 2;
/// `ForwardChunkRdma` response tag for hidden activations returned via RDMA MR.
const WIRE_OUTPUT_RDMA_HIDDEN: u8 = 4;

// ============================================================================
// libibverbs C ABI constants & #[repr(C)] structs (Linux x86_64/aarch64 + macOS arm64)
// ============================================================================

const IBV_PORT_ACTIVE: u32 = 4;

const IBV_MTU_1024: u32 = 3;
const IBV_MTU_4096: u32 = 5;

const IBV_LINK_LAYER_INFINIBAND: u8 = 1;
const IBV_LINK_LAYER_ETHERNET: u8 = 2;
const IBV_LINK_LAYER_THUNDERBOLT: u8 = 100;

const IBV_ACCESS_LOCAL_WRITE: u32 = 1;
const IBV_ACCESS_REMOTE_WRITE: u32 = 1 << 1;
const IBV_ACCESS_REMOTE_READ: u32 = 1 << 2;

const IBV_QPT_RC: u32 = 2;

const IBV_QPS_INIT: u32 = 1;
const IBV_QPS_RTR: u32 = 2;
const IBV_QPS_RTS: u32 = 3;

const IBV_QP_STATE: c_int = 1 << 0;
const IBV_QP_ACCESS_FLAGS: c_int = 1 << 3;
const IBV_QP_PKEY_INDEX: c_int = 1 << 4;
const IBV_QP_PORT: c_int = 1 << 5;
const IBV_QP_AV: c_int = 1 << 7;
const IBV_QP_PATH_MTU: c_int = 1 << 8;
const IBV_QP_TIMEOUT: c_int = 1 << 9;
const IBV_QP_RETRY_CNT: c_int = 1 << 10;
const IBV_QP_RNR_RETRY: c_int = 1 << 11;
const IBV_QP_RQ_PSN: c_int = 1 << 12;
const IBV_QP_MAX_QP_RD_ATOMIC: c_int = 1 << 13;
const IBV_QP_MIN_RNR_TIMER: c_int = 1 << 15;
const IBV_QP_SQ_PSN: c_int = 1 << 16;
const IBV_QP_MAX_DEST_RD_ATOMIC: c_int = 1 << 17;
const IBV_QP_DEST_QPN: c_int = 1 << 20;

const IBV_WR_RDMA_WRITE_WITH_IMM: u32 = 1;
const IBV_SEND_SIGNALED: u32 = 1 << 1;

const IBV_WC_SUCCESS: u32 = 0;
const IBV_WC_WITH_IMM: u32 = 1 << 1;

#[repr(C)]
#[derive(Clone, Copy)]
struct IbvGidGlobal {
    subnet_prefix: u64,
    interface_id: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
union IbvGid {
    raw: [u8; 16],
    global: IbvGidGlobal,
}

impl Default for IbvGid {
    fn default() -> Self {
        Self { raw: [0u8; 16] }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct IbvDeviceAttr {
    fw_ver: [u8; 64],
    node_guid: u64,
    sys_image_guid: u64,
    max_mr_size: u64,
    page_size_cap: u64,
    vendor_id: u32,
    vendor_part_id: u32,
    hw_ver: u32,
    int_fields: [c_int; 29],
    max_pkeys: u16,
    local_ca_ack_delay: u8,
    phys_port_cnt: u8,
}

impl Default for IbvDeviceAttr {
    fn default() -> Self {
        Self {
            fw_ver: [0u8; 64],
            node_guid: 0,
            sys_image_guid: 0,
            max_mr_size: 0,
            page_size_cap: 0,
            vendor_id: 0,
            vendor_part_id: 0,
            hw_ver: 0,
            int_fields: [0; 29],
            max_pkeys: 0,
            local_ca_ack_delay: 0,
            phys_port_cnt: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct IbvPortAttr {
    state: u32,
    max_mtu: u32,
    active_mtu: u32,
    gid_tbl_len: c_int,
    port_cap_flags: u32,
    max_msg_sz: u32,
    bad_pkey_cntr: u32,
    qkey_viol_cntr: u32,
    pkey_tbl_len: u16,
    lid: u16,
    sm_lid: u16,
    lmc: u8,
    max_vl_num: u8,
    sm_sl: u8,
    subnet_timeout: u8,
    init_type_reply: u8,
    active_width: u8,
    active_speed: u8,
    phys_state: u8,
    link_layer: u8,
    flags: u8,
    port_cap_flags2: u16,
    _pad: u16,
    active_speed_ex: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct IbvWc {
    wr_id: u64,
    status: u32,
    opcode: u32,
    vendor_err: u32,
    byte_len: u32,
    imm_data: u32,
    qp_num: u32,
    src_qp: u32,
    wc_flags: u32,
    pkey_index: u16,
    slid: u16,
    sl: u8,
    dlid_path_bits: u8,
}

#[repr(C)]
struct IbvPd {
    context: *mut IbvContextHead,
    handle: u32,
}

#[repr(C)]
struct IbvMr {
    context: *mut IbvContextHead,
    pd: *mut IbvPd,
    addr: *mut c_void,
    length: usize,
    handle: u32,
    lkey: u32,
    rkey: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct IbvGlobalRoute {
    dgid: IbvGid,
    flow_label: u32,
    sgid_index: u8,
    hop_limit: u8,
    traffic_class: u8,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct IbvAhAttr {
    grh: IbvGlobalRoute,
    dlid: u16,
    sl: u8,
    src_path_bits: u8,
    static_rate: u8,
    is_global: u8,
    port_num: u8,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
#[expect(
    clippy::struct_field_names,
    reason = "matches libibverbs struct ibv_qp_cap C field names"
)]
struct IbvQpCap {
    max_send_wr: u32,
    max_recv_wr: u32,
    max_send_sge: u32,
    max_recv_sge: u32,
    max_inline_data: u32,
}

#[repr(C)]
struct IbvQpInitAttr {
    qp_context: *mut c_void,
    send_cq: *mut IbvCqHead,
    recv_cq: *mut IbvCqHead,
    srq: *mut c_void,
    cap: IbvQpCap,
    qp_type: u32,
    sq_sig_all: c_int,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct IbvQpAttr {
    qp_state: u32,
    cur_qp_state: u32,
    path_mtu: u32,
    path_mig_state: u32,
    qkey: u32,
    rq_psn: u32,
    sq_psn: u32,
    dest_qp_num: u32,
    qp_access_flags: u32,
    cap: IbvQpCap,
    ah_attr: IbvAhAttr,
    alt_ah_attr: IbvAhAttr,
    pkey_index: u16,
    alt_pkey_index: u16,
    en_sqd_async_notify: u8,
    sq_draining: u8,
    max_rd_atomic: u8,
    max_dest_rd_atomic: u8,
    min_rnr_timer: u8,
    port_num: u8,
    timeout: u8,
    retry_cnt: u8,
    rnr_retry: u8,
    alt_port_num: u8,
    alt_timeout: u8,
    rate_limit: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct IbvSge {
    addr: u64,
    length: u32,
    lkey: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct IbvSendWrRdma {
    remote_addr: u64,
    rkey: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
union IbvSendWrWr {
    rdma: IbvSendWrRdma,
    _atomic_pad: [u64; 4],
}

#[repr(C)]
struct IbvSendWr {
    wr_id: u64,
    next: *mut Self,
    sg_list: *mut IbvSge,
    num_sge: c_int,
    opcode: u32,
    send_flags: u32,
    imm_data: u32,
    wr: IbvSendWrWr,
    qp_type: u32,
    _tail_union: [u64; 6],
}

#[repr(C)]
struct IbvRecvWr {
    wr_id: u64,
    next: *mut Self,
    sg_list: *mut IbvSge,
    num_sge: c_int,
}

type PollCqFn = unsafe extern "C" fn(*mut IbvCqHead, c_int, *mut IbvWc) -> c_int;
type PostSendFn =
    unsafe extern "C" fn(*mut IbvQpHead, *mut IbvSendWr, *mut *mut IbvSendWr) -> c_int;
type PostRecvFn =
    unsafe extern "C" fn(*mut IbvQpHead, *mut IbvRecvWr, *mut *mut IbvRecvWr) -> c_int;

/// Exact prefix of `struct ibv_context_ops` (32 function pointers, ABI frozen since libibverbs 1.1).
#[repr(C)]
struct IbvContextOps {
    _head: [*const c_void; 11],
    poll_cq: Option<PollCqFn>,
    _mid: [*const c_void; 13],
    post_send: Option<PostSendFn>,
    post_recv: Option<PostRecvFn>,
    _tail: [*const c_void; 5],
}

/// Prefix of `struct ibv_context` prior to platform-sized `pthread_mutex_t`.
#[repr(C)]
struct IbvContextHead {
    device: *mut IbvDeviceHead,
    ops: IbvContextOps,
}

/// Prefix of `struct ibv_qp` prior to platform-sized `pthread_mutex_t`.
#[repr(C)]
struct IbvQpHead {
    context: *mut IbvContextHead,
    qp_context: *mut c_void,
    pd: *mut IbvPd,
    send_cq: *mut IbvCqHead,
    recv_cq: *mut IbvCqHead,
    srq: *mut c_void,
    handle: u32,
    qp_num: u32,
    state: u32,
    qp_type: u32,
}

/// Prefix of `struct ibv_cq` prior to platform-sized `pthread_mutex_t`.
#[repr(C)]
struct IbvCqHead {
    context: *mut IbvContextHead,
    channel: *mut c_void,
    cq_context: *mut c_void,
    handle: u32,
    cqe: c_int,
}

/// Prefix of `struct ibv_device` (identical on Linux `rdma-core` and macOS `librdma.dylib`).
#[repr(C)]
struct IbvDeviceHead {
    _ops_dummy: [*const c_void; 2],
    node_type: c_int,
    transport_type: c_int,
}

// Compile-time ABI layout verification on 64-bit targets (Linux x86_64, Linux aarch64, macOS arm64).
#[cfg(target_pointer_width = "64")]
const _: () = {
    use std::mem::{align_of, offset_of, size_of};

    assert!(size_of::<IbvGid>() == 16 && align_of::<IbvGid>() == 8);
    assert!(size_of::<IbvDeviceAttr>() == 232 && align_of::<IbvDeviceAttr>() == 8);
    assert!(offset_of!(IbvDeviceAttr, node_guid) == 64);
    assert!(offset_of!(IbvDeviceAttr, phys_port_cnt) == 227);

    assert!(size_of::<IbvPortAttr>() == 56 && align_of::<IbvPortAttr>() == 4);
    assert!(offset_of!(IbvPortAttr, state) == 0);
    assert!(offset_of!(IbvPortAttr, active_mtu) == 8);
    assert!(offset_of!(IbvPortAttr, gid_tbl_len) == 12);
    assert!(offset_of!(IbvPortAttr, lid) == 34);
    assert!(offset_of!(IbvPortAttr, link_layer) == 46);
    assert!(offset_of!(IbvPortAttr, port_cap_flags2) == 48);

    assert!(size_of::<IbvWc>() == 48 && align_of::<IbvWc>() == 8);
    assert!(offset_of!(IbvWc, wr_id) == 0);
    assert!(offset_of!(IbvWc, status) == 8);
    assert!(offset_of!(IbvWc, opcode) == 12);
    assert!(offset_of!(IbvWc, byte_len) == 20);
    assert!(offset_of!(IbvWc, imm_data) == 24);
    assert!(offset_of!(IbvWc, qp_num) == 28);
    assert!(offset_of!(IbvWc, wc_flags) == 36);

    assert!(size_of::<IbvMr>() == 48 && align_of::<IbvMr>() == 8);
    assert!(offset_of!(IbvMr, addr) == 16);
    assert!(offset_of!(IbvMr, length) == 24);
    assert!(offset_of!(IbvMr, lkey) == 36);
    assert!(offset_of!(IbvMr, rkey) == 40);

    assert!(size_of::<IbvGlobalRoute>() == 24 && align_of::<IbvGlobalRoute>() == 8);
    assert!(size_of::<IbvAhAttr>() == 32 && align_of::<IbvAhAttr>() == 8);
    assert!(offset_of!(IbvAhAttr, grh) == 0);
    assert!(offset_of!(IbvAhAttr, dlid) == 24);
    assert!(offset_of!(IbvAhAttr, is_global) == 29);
    assert!(offset_of!(IbvAhAttr, port_num) == 30);

    assert!(size_of::<IbvQpCap>() == 20 && align_of::<IbvQpCap>() == 4);
    assert!(size_of::<IbvQpInitAttr>() == 64 && align_of::<IbvQpInitAttr>() == 8);
    assert!(offset_of!(IbvQpInitAttr, send_cq) == 8);
    assert!(offset_of!(IbvQpInitAttr, recv_cq) == 16);
    assert!(offset_of!(IbvQpInitAttr, cap) == 32);
    assert!(offset_of!(IbvQpInitAttr, qp_type) == 52);
    assert!(offset_of!(IbvQpInitAttr, sq_sig_all) == 56);

    assert!(size_of::<IbvQpAttr>() == 144 && align_of::<IbvQpAttr>() == 8);
    assert!(offset_of!(IbvQpAttr, qp_state) == 0);
    assert!(offset_of!(IbvQpAttr, path_mtu) == 8);
    assert!(offset_of!(IbvQpAttr, rq_psn) == 20);
    assert!(offset_of!(IbvQpAttr, sq_psn) == 24);
    assert!(offset_of!(IbvQpAttr, dest_qp_num) == 28);
    assert!(offset_of!(IbvQpAttr, qp_access_flags) == 32);
    assert!(offset_of!(IbvQpAttr, ah_attr) == 56);
    assert!(offset_of!(IbvQpAttr, alt_ah_attr) == 88);
    assert!(offset_of!(IbvQpAttr, pkey_index) == 120);
    assert!(offset_of!(IbvQpAttr, port_num) == 129);
    assert!(offset_of!(IbvQpAttr, timeout) == 130);
    assert!(offset_of!(IbvQpAttr, retry_cnt) == 131);
    assert!(offset_of!(IbvQpAttr, rnr_retry) == 132);
    assert!(offset_of!(IbvQpAttr, rate_limit) == 136);

    assert!(size_of::<IbvSge>() == 16 && align_of::<IbvSge>() == 8);
    assert!(size_of::<IbvSendWr>() == 128 && align_of::<IbvSendWr>() == 8);
    assert!(offset_of!(IbvSendWr, sg_list) == 16);
    assert!(offset_of!(IbvSendWr, num_sge) == 24);
    assert!(offset_of!(IbvSendWr, opcode) == 28);
    assert!(offset_of!(IbvSendWr, send_flags) == 32);
    assert!(offset_of!(IbvSendWr, imm_data) == 36);
    assert!(offset_of!(IbvSendWr, wr) == 40);
    assert!(offset_of!(IbvSendWr, qp_type) == 72);

    assert!(size_of::<IbvRecvWr>() == 32 && align_of::<IbvRecvWr>() == 8);
    assert!(offset_of!(IbvRecvWr, num_sge) == 24);

    assert!(size_of::<IbvContextOps>() == 256 && align_of::<IbvContextOps>() == 8);
    assert!(offset_of!(IbvContextOps, poll_cq) == 88);
    assert!(offset_of!(IbvContextOps, post_send) == 200);
    assert!(offset_of!(IbvContextOps, post_recv) == 208);

    assert!(offset_of!(IbvContextHead, ops) == 8);
    assert!(offset_of!(IbvQpHead, context) == 0);
    assert!(offset_of!(IbvQpHead, qp_num) == 52);
    assert!(offset_of!(IbvCqHead, context) == 0);
    assert!(offset_of!(IbvDeviceHead, node_type) == 16);
    assert!(offset_of!(IbvDeviceHead, transport_type) == 20);
};

// ============================================================================
// Dynamic libibverbs Loader (IbvApi)
// ============================================================================

type GetDeviceListFn = unsafe extern "C" fn(*mut c_int) -> *mut *mut IbvDeviceHead;
type FreeDeviceListFn = unsafe extern "C" fn(*mut *mut IbvDeviceHead);
type GetDeviceNameFn = unsafe extern "C" fn(*mut IbvDeviceHead) -> *const c_char;
type GetDeviceGuidFn = unsafe extern "C" fn(*mut IbvDeviceHead) -> u64;
type OpenDeviceFn = unsafe extern "C" fn(*mut IbvDeviceHead) -> *mut IbvContextHead;
type CloseDeviceFn = unsafe extern "C" fn(*mut IbvContextHead) -> c_int;
type AllocPdFn = unsafe extern "C" fn(*mut IbvContextHead) -> *mut IbvPd;
type DeallocPdFn = unsafe extern "C" fn(*mut IbvPd) -> c_int;
type RegMrFn = unsafe extern "C" fn(*mut IbvPd, *mut c_void, usize, c_int) -> *mut IbvMr;
type RegMrIova2Fn = unsafe extern "C" fn(*mut IbvPd, *mut c_void, usize, u64, c_uint) -> *mut IbvMr;
type DeregMrFn = unsafe extern "C" fn(*mut IbvMr) -> c_int;
type CreateCqFn = unsafe extern "C" fn(
    *mut IbvContextHead,
    c_int,
    *mut c_void,
    *mut c_void,
    c_int,
) -> *mut IbvCqHead;
type DestroyCqFn = unsafe extern "C" fn(*mut IbvCqHead) -> c_int;
type CreateQpFn = unsafe extern "C" fn(*mut IbvPd, *mut IbvQpInitAttr) -> *mut IbvQpHead;
type DestroyQpFn = unsafe extern "C" fn(*mut IbvQpHead) -> c_int;
type ModifyQpFn = unsafe extern "C" fn(*mut IbvQpHead, *mut IbvQpAttr, c_int) -> c_int;
type QueryPortFn = unsafe extern "C" fn(*mut IbvContextHead, u8, *mut IbvPortAttr) -> c_int;
type QueryGidFn = unsafe extern "C" fn(*mut IbvContextHead, u8, c_int, *mut IbvGid) -> c_int;
type QueryDeviceFn = unsafe extern "C" fn(*mut IbvContextHead, *mut IbvDeviceAttr) -> c_int;
type WcStatusStrFn = unsafe extern "C" fn(u32) -> *const c_char;

/// Dynamically loaded `libibverbs` function table backed by `libloading`.
pub struct IbvApi {
    _lib: Library,
    library_path: String,
    get_device_list: GetDeviceListFn,
    free_device_list: FreeDeviceListFn,
    get_device_name: GetDeviceNameFn,
    get_device_guid: Option<GetDeviceGuidFn>,
    open_device: OpenDeviceFn,
    close_device: CloseDeviceFn,
    alloc_pd: AllocPdFn,
    dealloc_pd: DeallocPdFn,
    reg_mr: Option<RegMrFn>,
    reg_mr_iova2: Option<RegMrIova2Fn>,
    dereg_mr: DeregMrFn,
    create_cq: CreateCqFn,
    destroy_cq: DestroyCqFn,
    create_qp: CreateQpFn,
    destroy_qp: DestroyQpFn,
    modify_qp: ModifyQpFn,
    query_port: QueryPortFn,
    query_gid: QueryGidFn,
    query_device: Option<QueryDeviceFn>,
    wc_status_str: Option<WcStatusStrFn>,
}

// SAFETY: Resolved `libibverbs` function pointers and the `Library` handle are immutable and
// safe to share across threads; callers uphold per-QP/CQ synchronization.
unsafe impl Send for IbvApi {}
// SAFETY: See above.
unsafe impl Sync for IbvApi {}

impl fmt::Debug for IbvApi {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("IbvApi")
            .field("library_path", &self.library_path)
            .finish_non_exhaustive()
    }
}

fn candidate_ibverbs_paths() -> &'static [&'static str] {
    #[cfg(target_os = "linux")]
    {
        &["libibverbs.so.1", "libibverbs.so"]
    }
    #[cfg(target_os = "macos")]
    {
        &[
            "/usr/lib/librdma.dylib",
            "/usr/lib/rdma/libibverbs.dylib",
            "libibverbs.dylib",
            "/usr/lib/libibverbs.dylib",
            "/opt/homebrew/lib/libibverbs.dylib",
            "/usr/local/lib/libibverbs.dylib",
        ]
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        &[]
    }
}

unsafe fn load_sym<T: Copy>(lib: &Library, name: &[u8]) -> Result<T> {
    // SAFETY: Caller ensures `T` matches the C ABI signature of `name` in `libibverbs`.
    let sym = unsafe { lib.get::<T>(name) }.with_context(|| {
        format!(
            "missing libibverbs symbol {:?}",
            CStr::from_bytes_with_nul(name)
        )
    })?;
    Ok(*sym)
}

unsafe fn load_opt_sym<T: Copy>(lib: &Library, name: &[u8]) -> Option<T> {
    // SAFETY: Caller ensures `T` matches the C ABI signature of `name` in `libibverbs`.
    unsafe { lib.get::<T>(name) }.ok().map(|s| *s)
}

impl IbvApi {
    /// Dynamically loads `libibverbs` (cached once per process) and resolves standard verbs ABI
    /// symbols. Returns an informative error if `libibverbs` is absent on this host.
    pub fn load() -> Result<Arc<Self>> {
        static CACHE: OnceLock<Result<Arc<IbvApi>, String>> = OnceLock::new();
        let entry = CACHE.get_or_init(|| {
            Self::load_uncached()
                .map(Arc::new)
                .map_err(|e| format!("{e:#}"))
        });
        match entry {
            Ok(api) => Ok(Arc::clone(api)),
            Err(msg) => bail!("{msg}"),
        }
    }

    /// Path or soname from which `libibverbs` was loaded.
    #[must_use]
    pub fn library_path(&self) -> &str {
        &self.library_path
    }

    fn load_uncached() -> Result<Self> {
        let candidates = candidate_ibverbs_paths();
        if candidates.is_empty() {
            bail!("dynamic libibverbs RDMA is not supported on this operating system");
        }

        let mut errs = Vec::new();
        let mut loaded: Option<(Library, String)> = None;
        for &path in candidates {
            // SAFETY: Loading a system shared library (`libibverbs` / `librdma`).
            match unsafe { Library::new(path) } {
                Ok(lib) => {
                    loaded = Some((lib, path.to_owned()));
                    break;
                }
                Err(e) => errs.push(format!("{path}: {e}")),
            }
        }
        let Some((lib, library_path)) = loaded else {
            bail!("unable to load libibverbs ({})", errs.join("; "));
        };

        // SAFETY: Every symbol signature matches `<infiniband/verbs.h>` on Linux and macOS.
        unsafe {
            let get_device_list = load_sym(&lib, b"ibv_get_device_list\0")?;
            let free_device_list = load_sym(&lib, b"ibv_free_device_list\0")?;
            let get_device_name = load_sym(&lib, b"ibv_get_device_name\0")?;
            let get_device_guid = load_opt_sym(&lib, b"ibv_get_device_guid\0");
            let open_device = load_sym(&lib, b"ibv_open_device\0")?;
            let close_device = load_sym(&lib, b"ibv_close_device\0")?;
            let alloc_pd = load_sym(&lib, b"ibv_alloc_pd\0")?;
            let dealloc_pd = load_sym(&lib, b"ibv_dealloc_pd\0")?;
            let reg_mr = load_opt_sym(&lib, b"ibv_reg_mr\0");
            let reg_mr_iova2 = load_opt_sym(&lib, b"ibv_reg_mr_iova2\0");
            ensure!(
                reg_mr.is_some() || reg_mr_iova2.is_some(),
                "libibverbs ({library_path}) exports neither ibv_reg_mr nor ibv_reg_mr_iova2"
            );
            let dereg_mr = load_sym(&lib, b"ibv_dereg_mr\0")?;
            let create_cq = load_sym(&lib, b"ibv_create_cq\0")?;
            let destroy_cq = load_sym(&lib, b"ibv_destroy_cq\0")?;
            let create_qp = load_sym(&lib, b"ibv_create_qp\0")?;
            let destroy_qp = load_sym(&lib, b"ibv_destroy_qp\0")?;
            let modify_qp = load_sym(&lib, b"ibv_modify_qp\0")?;
            let query_port = load_sym(&lib, b"ibv_query_port\0")?;
            let query_gid = load_sym(&lib, b"ibv_query_gid\0")?;
            let query_device = load_opt_sym(&lib, b"ibv_query_device\0");
            let wc_status_str = load_opt_sym(&lib, b"ibv_wc_status_str\0");

            Ok(Self {
                _lib: lib,
                library_path,
                get_device_list,
                free_device_list,
                get_device_name,
                get_device_guid,
                open_device,
                close_device,
                alloc_pd,
                dealloc_pd,
                reg_mr,
                reg_mr_iova2,
                dereg_mr,
                create_cq,
                destroy_cq,
                create_qp,
                destroy_qp,
                modify_qp,
                query_port,
                query_gid,
                query_device,
                wc_status_str,
            })
        }
    }

    unsafe fn reg_mr_raw(
        &self,
        pd: *mut IbvPd,
        addr: *mut c_void,
        length: usize,
        access: u32,
    ) -> *mut IbvMr {
        if let Some(f) = self.reg_mr_iova2 {
            // SAFETY: Caller passes valid PD and pinned/live `[addr..addr+length)`.
            return unsafe { f(pd, addr, length, addr as u64, access as c_uint) };
        }
        if let Some(f) = self.reg_mr {
            // SAFETY: Caller passes valid PD and live `[addr..addr+length)`.
            #[expect(
                clippy::cast_possible_wrap,
                reason = "standard ibv_access_flags bitmask fits in positive c_int"
            )]
            return unsafe { f(pd, addr, length, access as c_int) };
        }
        ptr::null_mut()
    }

    unsafe fn post_send_raw(
        qp: *mut IbvQpHead,
        wr: *mut IbvSendWr,
        bad_wr: *mut *mut IbvSendWr,
    ) -> Result<()> {
        ensure!(!qp.is_null(), "ibv_post_send called with null qp");
        // SAFETY: `qp` is a valid live `ibv_qp` returned by `ibv_create_qp`.
        let ctx = unsafe { (*qp).context };
        ensure!(!ctx.is_null(), "ibv_qp has null context");
        // SAFETY: `ctx` is a valid `ibv_context` with populated `ops` vtable.
        let f = unsafe { (*ctx).ops.post_send }.context("ibv_context::ops.post_send is null")?;
        // SAFETY: Invoking verbs driver `post_send` with valid QP and WR list.
        let rc = unsafe { f(qp, wr, bad_wr) };
        ensure!(rc == 0, "ibv_post_send failed with errno {rc}");
        Ok(())
    }

    unsafe fn post_recv_raw(
        qp: *mut IbvQpHead,
        wr: *mut IbvRecvWr,
        bad_wr: *mut *mut IbvRecvWr,
    ) -> Result<()> {
        ensure!(!qp.is_null(), "ibv_post_recv called with null qp");
        // SAFETY: `qp` is a valid live `ibv_qp` returned by `ibv_create_qp`.
        let ctx = unsafe { (*qp).context };
        ensure!(!ctx.is_null(), "ibv_qp has null context");
        // SAFETY: `ctx` is a valid `ibv_context` with populated `ops` vtable.
        let f = unsafe { (*ctx).ops.post_recv }.context("ibv_context::ops.post_recv is null")?;
        // SAFETY: Invoking verbs driver `post_recv` with valid QP and WR list.
        let rc = unsafe { f(qp, wr, bad_wr) };
        ensure!(rc == 0, "ibv_post_recv failed with errno {rc}");
        Ok(())
    }

    unsafe fn poll_cq_raw(cq: *mut IbvCqHead, num_entries: c_int, wc: *mut IbvWc) -> Result<c_int> {
        ensure!(!cq.is_null(), "ibv_poll_cq called with null cq");
        // SAFETY: `cq` is a valid live `ibv_cq` returned by `ibv_create_cq`.
        let ctx = unsafe { (*cq).context };
        ensure!(!ctx.is_null(), "ibv_cq has null context");
        // SAFETY: `ctx` is a valid `ibv_context` with populated `ops` vtable.
        let f = unsafe { (*ctx).ops.poll_cq }.context("ibv_context::ops.poll_cq is null")?;
        // SAFETY: Invoking verbs driver `poll_cq` with valid CQ and output `IbvWc` array.
        let n = unsafe { f(cq, num_entries, wc) };
        ensure!(n >= 0, "ibv_poll_cq failed with code {n}");
        Ok(n)
    }

    fn wc_status_name(&self, status: u32) -> String {
        if let Some(f) = self.wc_status_str {
            // SAFETY: `ibv_wc_status_str` returns a static NUL-terminated string.
            let ptr = unsafe { f(status) };
            if !ptr.is_null() {
                // SAFETY: Non-null static C string from `libibverbs`.
                return unsafe { CStr::from_ptr(ptr) }
                    .to_string_lossy()
                    .into_owned();
            }
        }
        format!("status={status}")
    }
}

// ============================================================================
// Device Discovery (RdmaDeviceInfo & probe_rdma_devices)
// ============================================================================

/// Hardware metadata for one locally discovered `libibverbs` RDMA HCA / port.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RdmaDeviceInfo {
    /// Kernel RDMA device name (e.g. `"mlx5_0"`, `"rocep1s0f0"`, `"rdma_en2"`).
    pub name: String,
    /// 64-bit node GUID (`ibv_get_device_guid`).
    pub node_guid: u64,
    /// `ibv_node_type` (`1` = CA, `4` = RNIC, `100` = Thunderbolt).
    pub node_type: i32,
    /// `ibv_transport_type` (`0` = IB, `1` = iWARP, `100` = Thunderbolt).
    pub transport_type: i32,
    /// Selected 1-based physical port number.
    pub port_num: u8,
    /// `true` if `port_num` is in `IBV_PORT_ACTIVE` state.
    pub active: bool,
    /// Link layer (`1` = InfiniBand, `2` = Ethernet/RoCEv2, `100` = Thunderbolt).
    pub link_layer: u8,
    /// Active MTU enum (`1`=256, `2`=512, `3`=1024, `4`=2048, `5`=4096).
    pub active_mtu: u32,
    /// InfiniBand Local Identifier (`0` on RoCEv2 / Ethernet / Thunderbolt).
    pub lid: u16,
    /// Selected GID table index.
    pub gid_index: u8,
    /// 128-bit GID bytes at `gid_index`.
    pub gid: [u8; 16],
}

impl RdmaDeviceInfo {
    /// Human-readable link layer label.
    #[must_use]
    pub const fn link_layer_name(&self) -> &'static str {
        match self.link_layer {
            IBV_LINK_LAYER_INFINIBAND => "InfiniBand",
            IBV_LINK_LAYER_ETHERNET => "RoCEv2/Ethernet",
            IBV_LINK_LAYER_THUNDERBOLT => "Thunderbolt",
            _ => "Unknown",
        }
    }

    /// Formats the 128-bit GID in standard IPv6 colon-hex notation.
    #[must_use]
    pub fn format_gid(&self) -> String {
        let g = &self.gid;
        format!(
            "{:02x}{:02x}:{:02x}{:02x}:{:02x}{:02x}:{:02x}{:02x}:{:02x}{:02x}:{:02x}{:02x}:{:02x}{:02x}:{:02x}{:02x}",
            g[0],
            g[1],
            g[2],
            g[3],
            g[4],
            g[5],
            g[6],
            g[7],
            g[8],
            g[9],
            g[10],
            g[11],
            g[12],
            g[13],
            g[14],
            g[15],
        )
    }
}

fn is_ipv4_mapped_gid(raw: &[u8; 16]) -> bool {
    raw[..10].iter().all(|&b| b == 0) && raw[10] == 0xFF && raw[11] == 0xFF && raw[12..16] != [0; 4]
}

fn is_nonzero_gid(raw: &[u8; 16]) -> bool {
    raw.iter().any(|&b| b != 0)
}

unsafe fn select_gid(
    api: &IbvApi,
    ctx: *mut IbvContextHead,
    port_num: u8,
    gid_tbl_len: c_int,
    link_layer: u8,
) -> (u8, [u8; 16]) {
    if let Ok(env_idx) = std::env::var("SIPHON_RDMA_GID_INDEX")
        && let Ok(idx) = env_idx.trim().parse::<u8>()
    {
        let mut gid = IbvGid::default();
        // SAFETY: `ctx` is an open `ibv_context`; `gid` is valid writable memory.
        if unsafe { (api.query_gid)(ctx, port_num, c_int::from(idx), &raw mut gid) } == 0 {
            // SAFETY: Reading raw byte view of initialized `IbvGid`.
            return (idx, unsafe { gid.raw });
        }
    }

    let max_idx = u8::try_from(gid_tbl_len.clamp(1, 32)).unwrap_or(1);
    let mut first_nonzero: Option<(u8, [u8; 16])> = None;
    let mut idx0 = [0u8; 16];

    for i in 0..max_idx {
        let mut gid = IbvGid::default();
        // SAFETY: `ctx` is an open `ibv_context`; `gid` is valid writable memory.
        if unsafe { (api.query_gid)(ctx, port_num, c_int::from(i), &raw mut gid) } != 0 {
            continue;
        }
        // SAFETY: Reading raw byte view of initialized `IbvGid`.
        let raw = unsafe { gid.raw };
        if i == 0 {
            idx0 = raw;
        }
        if !is_nonzero_gid(&raw) {
            continue;
        }
        if first_nonzero.is_none() {
            first_nonzero = Some((i, raw));
        }
        // On RoCEv2 Ethernet HCAs (e.g. ConnectX-7 / DGX Spark), prefer IPv4-mapped GIDs
        // (`::ffff:a.b.c.d`) over link-local `fe80::` entries so L3/L2 RoCEv2 routing works.
        if link_layer == IBV_LINK_LAYER_ETHERNET && is_ipv4_mapped_gid(&raw) {
            return (i, raw);
        }
    }

    first_nonzero.unwrap_or((0, idx0))
}

unsafe fn query_device_info(api: &IbvApi, dev: *mut IbvDeviceHead) -> Option<RdmaDeviceInfo> {
    if dev.is_null() {
        return None;
    }
    // SAFETY: `dev` is a valid element of `ibv_get_device_list`.
    let name_ptr = unsafe { (api.get_device_name)(dev) };
    let name = if name_ptr.is_null() {
        "<unnamed>".to_owned()
    } else {
        // SAFETY: `ibv_get_device_name` returns a NUL-terminated string.
        unsafe { CStr::from_ptr(name_ptr) }
            .to_string_lossy()
            .into_owned()
    };
    let node_guid = api
        .get_device_guid
        // SAFETY: `dev` is a valid `ibv_device`.
        .map_or(0, |f| unsafe { f(dev) });
    // SAFETY: `node_type` and `transport_type` sit in the fixed `IbvDeviceHead` prefix.
    let (node_type, transport_type) = unsafe { ((*dev).node_type, (*dev).transport_type) };

    // SAFETY: Opening `dev` to inspect port state and GID table.
    let ctx = unsafe { (api.open_device)(dev) };
    if ctx.is_null() {
        return Some(RdmaDeviceInfo {
            name,
            node_guid,
            node_type,
            transport_type,
            port_num: 1,
            active: false,
            link_layer: 0,
            active_mtu: IBV_MTU_1024,
            lid: 0,
            gid_index: 0,
            gid: [0u8; 16],
        });
    }

    let mut phys_port_cnt: u8 = 1;
    if let Some(qdev) = api.query_device {
        let mut dattr = IbvDeviceAttr::default();
        // SAFETY: `ctx` is an open `ibv_context`.
        if unsafe { qdev(ctx, &raw mut dattr) } == 0 && dattr.phys_port_cnt > 0 {
            phys_port_cnt = dattr.phys_port_cnt;
        }
    }

    let forced_port = std::env::var("SIPHON_RDMA_PORT")
        .ok()
        .and_then(|s| s.trim().parse::<u8>().ok())
        .filter(|&p| p >= 1);

    let mut best_port: u8 = forced_port.unwrap_or(1);
    let mut best_attr = IbvPortAttr::default();

    let port_range = if let Some(p) = forced_port {
        p..=p
    } else {
        1..=phys_port_cnt
    };

    for port in port_range {
        let mut pattr = IbvPortAttr::default();
        // SAFETY: `ctx` is an open `ibv_context`; `pattr` is zero-initialized.
        if unsafe { (api.query_port)(ctx, port, &raw mut pattr) } != 0 {
            continue;
        }
        if pattr.state == IBV_PORT_ACTIVE {
            best_port = port;
            best_attr = pattr;
            break;
        }
        if port == 1 {
            best_port = port;
            best_attr = pattr;
        }
    }

    // SAFETY: `ctx` is still open.
    let (gid_index, gid) = unsafe {
        select_gid(
            api,
            ctx,
            best_port,
            best_attr.gid_tbl_len,
            best_attr.link_layer,
        )
    };

    // SAFETY: Balancing `ibv_open_device` with `ibv_close_device`.
    let _ = unsafe { (api.close_device)(ctx) };

    Some(RdmaDeviceInfo {
        name,
        node_guid,
        node_type,
        transport_type,
        port_num: best_port,
        active: best_attr.state == IBV_PORT_ACTIVE,
        link_layer: best_attr.link_layer,
        active_mtu: if (1..=IBV_MTU_4096).contains(&best_attr.active_mtu) {
            best_attr.active_mtu
        } else {
            IBV_MTU_1024
        },
        lid: best_attr.lid,
        gid_index,
        gid,
    })
}

/// Probes all locally available `libibverbs` RDMA devices.
///
/// Returns an empty `Vec` gracefully if `libibverbs` is not installed or no RDMA HCAs exist.
/// Never panics.
#[must_use]
pub fn probe_rdma_devices() -> Vec<RdmaDeviceInfo> {
    let Ok(api) = IbvApi::load() else {
        return Vec::new();
    };
    let mut num_devices: c_int = 0;
    // SAFETY: `num_devices` is valid writable memory; returned list is freed below.
    let list = unsafe { (api.get_device_list)(&raw mut num_devices) };
    if list.is_null() {
        return Vec::new();
    }
    let count = usize::try_from(num_devices).unwrap_or(0);
    let mut devices = Vec::with_capacity(count);
    for i in 0..count {
        // SAFETY: `i < count` within the array returned by `ibv_get_device_list`.
        let dev = unsafe { *list.add(i) };
        // SAFETY: `dev` is a valid device entry until `ibv_free_device_list`.
        if let Some(info) = unsafe { query_device_info(&api, dev) } {
            devices.push(info);
        }
    }
    // SAFETY: `list` was returned by `ibv_get_device_list` and is freed once.
    unsafe { (api.free_device_list)(list) };
    devices
}

// ============================================================================
// Transport Mode Selector (RdmaTransport)
// ============================================================================

/// Inter-stage transport selection mode for `--pp-transport <auto|tcp|rdma>`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum RdmaTransport {
    /// Prefer RDMA (`libibverbs`) when both local host and peer expose an active RDMA HCA,
    /// cleanly falling back to [`TcpStageTransport`] otherwise.
    #[default]
    Auto,
    /// Always use TCP (`TcpStageTransport`).
    Tcp,
    /// Require RDMA (`RdmaStageTransport`); fail if `libibverbs` or peer RDMA is unavailable.
    Rdma,
}

impl RdmaTransport {
    /// Canonical lowercase CLI name (`"auto"`, `"tcp"`, or `"rdma"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Tcp => "tcp",
            Self::Rdma => "rdma",
        }
    }

    /// Connects to a remote pipeline stage worker at `addr` using the configured transport mode.
    ///
    /// - [`Self::Tcp`]: connects via [`TcpStageTransport`].
    /// - [`Self::Rdma`]: connects via [`RdmaStageTransport`] (fails if RDMA is unavailable).
    /// - [`Self::Auto`]: performs `Hello` over TCP, attempts an in-band RDMA upgrade when a local
    ///   active RDMA HCA is present, and falls back to [`TcpStageTransport`] on the same socket
    ///   with a single diagnostic line if RDMA is unavailable on either side.
    pub fn connect_stage(self, addr: impl ToSocketAddrs) -> Result<Box<dyn StageTransport>> {
        match self {
            Self::Tcp => Ok(Box::new(TcpStageTransport::connect(addr)?)),
            Self::Rdma => Ok(Box::new(RdmaStageTransport::connect(addr)?)),
            Self::Auto => connect_stage_auto(addr),
        }
    }
}

impl fmt::Display for RdmaTransport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for RdmaTransport {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "tcp" => Ok(Self::Tcp),
            "rdma" => Ok(Self::Rdma),
            other => bail!("invalid --pp-transport {other:?}: expected auto, tcp, or rdma"),
        }
    }
}

// ============================================================================
// Out-of-Band QP Bootstrap Wire Info (RdmaQpInfo)
// ============================================================================

/// Out-of-band RC Queue Pair & Memory Region metadata exchanged over TCP during bootstrap.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RdmaQpInfo {
    /// InfiniBand Local Identifier (`0` on RoCEv2 / Ethernet / Thunderbolt).
    pub lid: u16,
    /// Queue Pair Number (`ibv_qp::qp_num`).
    pub qpn: u32,
    /// Initial 24-bit Packet Sequence Number (`psn & 0x00FF_FFFF`).
    pub psn: u32,
    /// 128-bit Global Identifier (RoCEv2 / IB / TB5 GID).
    pub gid: [u8; 16],
    /// Remote key (`ibv_mr::rkey`) authorizing peer `RDMA_WRITE_WITH_IMM` into the RX slab.
    pub rkey: u32,
    /// Base virtual address of the peer-writable RX slab.
    pub vaddr: u64,
    /// Byte capacity of the peer-writable RX slab.
    pub buf_len: u32,
}

impl RdmaQpInfo {
    /// Fixed little-endian binary wire size in bytes (`2 + 4 + 4 + 16 + 4 + 8 + 4`).
    pub const WIRE_SIZE: usize = 42;

    /// Encodes `self` into a fixed 42-byte little-endian binary representation.
    #[must_use]
    pub fn encode(&self) -> [u8; Self::WIRE_SIZE] {
        let mut out = [0u8; Self::WIRE_SIZE];
        out[0..2].copy_from_slice(&self.lid.to_le_bytes());
        out[2..6].copy_from_slice(&self.qpn.to_le_bytes());
        out[6..10].copy_from_slice(&(self.psn & 0x00FF_FFFF).to_le_bytes());
        out[10..26].copy_from_slice(&self.gid);
        out[26..30].copy_from_slice(&self.rkey.to_le_bytes());
        out[30..38].copy_from_slice(&self.vaddr.to_le_bytes());
        out[38..42].copy_from_slice(&self.buf_len.to_le_bytes());
        out
    }

    /// Decodes a 42-byte little-endian binary payload into [`RdmaQpInfo`].
    pub fn decode(bytes: &[u8]) -> Result<Self> {
        ensure!(
            bytes.len() == Self::WIRE_SIZE,
            "invalid RdmaQpInfo wire length {} (expected {})",
            bytes.len(),
            Self::WIRE_SIZE
        );
        let lid = u16::from_le_bytes(bytes[0..2].try_into().expect("2 bytes"));
        let qpn = u32::from_le_bytes(bytes[2..6].try_into().expect("4 bytes"));
        let psn = u32::from_le_bytes(bytes[6..10].try_into().expect("4 bytes")) & 0x00FF_FFFF;
        let mut gid = [0u8; 16];
        gid.copy_from_slice(&bytes[10..26]);
        let rkey = u32::from_le_bytes(bytes[26..30].try_into().expect("4 bytes"));
        let vaddr = u64::from_le_bytes(bytes[30..38].try_into().expect("8 bytes"));
        let buf_len = u32::from_le_bytes(bytes[38..42].try_into().expect("4 bytes"));
        Ok(Self {
            lid,
            qpn,
            psn,
            gid,
            rkey,
            vaddr,
            buf_len,
        })
    }
}

// ============================================================================
// Page-Aligned Registered Memory Region Slab (AlignedSlab)
// ============================================================================

struct AlignedSlab {
    ptr: NonNull<u8>,
    layout: Layout,
    half_len: usize,
}

// SAFETY: `AlignedSlab` uniquely owns its heap allocation and is never aliased without `&mut`.
unsafe impl Send for AlignedSlab {}

impl AlignedSlab {
    fn new(half_len: usize) -> Result<Self> {
        ensure!(
            half_len >= 4096,
            "RDMA slab size ({half_len}) must be >= 4096"
        );
        let total = half_len
            .checked_mul(2)
            .context("RDMA slab byte size overflow")?;
        let layout = Layout::from_size_align(total, 4096)
            .context("invalid 4096-byte aligned RDMA slab layout")?;
        // SAFETY: `total > 0` and alignment is a valid power of two (4096).
        let raw = unsafe { alloc_zeroed(layout) };
        let ptr = NonNull::new(raw)
            .ok_or_else(|| anyhow!("failed to allocate {total}-byte aligned RDMA MR slab"))?;
        Ok(Self {
            ptr,
            layout,
            half_len,
        })
    }

    const fn base_ptr(&self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    const fn total_len(&self) -> usize {
        self.half_len * 2
    }

    fn tx_addr(&self) -> u64 {
        self.ptr.as_ptr() as u64
    }

    fn rx_addr(&self) -> u64 {
        // SAFETY: `half_len` lies strictly inside the `2 * half_len` allocation.
        unsafe { self.ptr.as_ptr().add(self.half_len) as u64 }
    }

    fn tx_slice_mut(&mut self) -> &mut [u8] {
        // SAFETY: `[0..half_len]` is exclusively owned by `&mut self`.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.half_len) }
    }

    fn rx_slice(&self) -> &[u8] {
        // SAFETY: `[half_len..2*half_len]` is live for the lifetime of `self`.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr().add(self.half_len), self.half_len) }
    }
}

impl Drop for AlignedSlab {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` was allocated with `self.layout` in `AlignedSlab::new`.
        unsafe { dealloc(self.ptr.as_ptr(), self.layout) };
    }
}

// ============================================================================
// Reliable Connected QP Endpoint (RdmaLink)
// ============================================================================

fn configured_slab_bytes() -> usize {
    std::env::var("SIPHON_RDMA_SLAB_BYTES")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|v| (4096..=512 * 1024 * 1024).contains(v))
        .map_or(DEFAULT_RDMA_SLAB_BYTES, |v| (v + 4095) & !4095)
}

fn generate_initial_psn(qpn: u32) -> u32 {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0x12_3456_u32, |d| d.subsec_nanos());
    (qpn.wrapping_mul(2_654_435_761) ^ nanos) & 0x00FF_FFFF
}

/// Live Reliable Connected (RC) `libibverbs` Queue Pair endpoint with pre-registered TX/RX slabs.
pub struct RdmaLink {
    api: Arc<IbvApi>,
    device: RdmaDeviceInfo,
    ctx: *mut IbvContextHead,
    pd: *mut IbvPd,
    mr: *mut IbvMr,
    send_cq: *mut IbvCqHead,
    recv_cq: *mut IbvCqHead,
    qp: *mut IbvQpHead,
    slab: AlignedSlab,
    local_info: RdmaQpInfo,
    remote_info: Option<RdmaQpInfo>,
    lkey: u32,
    wr_counter: u64,
}

// SAFETY: `RdmaLink` exclusively owns its verbs handles and aligned MR slab, and every operation
// requires `&mut self` (serialized per-QP/CQ access).
unsafe impl Send for RdmaLink {}

impl RdmaLink {
    /// Opens an active local RDMA HCA (honoring optional `SIPHON_RDMA_DEV`), allocates PD/CQs/MR/QP,
    /// and transitions the RC QP `RESET -> INIT`.
    pub fn open(slab_bytes: usize) -> Result<Self> {
        let api = IbvApi::load().context("loading libibverbs")?;
        let preferred_dev = std::env::var("SIPHON_RDMA_DEV").ok();

        let mut num_devices: c_int = 0;
        // SAFETY: `num_devices` is valid writable memory; `list` is freed before return.
        let list = unsafe { (api.get_device_list)(&raw mut num_devices) };
        ensure!(
            !list.is_null() && num_devices > 0,
            "no RDMA HCA devices found via {}",
            api.library_path()
        );
        let count = usize::try_from(num_devices).unwrap_or(0);

        let mut chosen: Option<(usize, RdmaDeviceInfo)> = None;
        for i in 0..count {
            // SAFETY: `i < count` within `list`.
            let dev = unsafe { *list.add(i) };
            // SAFETY: `dev` is valid until `ibv_free_device_list`.
            let Some(info) = (unsafe { query_device_info(&api, dev) }) else {
                continue;
            };
            if let Some(ref want) = preferred_dev {
                if info.name == want.trim() {
                    chosen = Some((i, info));
                    break;
                }
                continue;
            }
            if info.active {
                chosen = Some((i, info));
                break;
            }
        }

        let Some((idx, device)) = chosen else {
            // SAFETY: Freeing device list before returning error.
            unsafe { (api.free_device_list)(list) };
            if let Some(want) = preferred_dev {
                bail!("requested SIPHON_RDMA_DEV={want:?} not found among {count} RDMA HCA(s)");
            }
            bail!("no active RDMA HCA port found among {count} RDMA device(s)");
        };

        // SAFETY: Opening selected device before freeing `list`.
        let ctx = unsafe { (api.open_device)(*list.add(idx)) };
        // SAFETY: `list` is no longer needed once `open_device` completes.
        unsafe { (api.free_device_list)(list) };
        ensure!(
            !ctx.is_null(),
            "ibv_open_device({}) returned null",
            device.name
        );

        Self::init_on_ctx(api, device, ctx, slab_bytes)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "sequential verbs PD/MR/CQ/QP initialization with reverse-order error cleanup"
    )]
    fn init_on_ctx(
        api: Arc<IbvApi>,
        device: RdmaDeviceInfo,
        ctx: *mut IbvContextHead,
        slab_bytes: usize,
    ) -> Result<Self> {
        let slab = match AlignedSlab::new(slab_bytes) {
            Ok(s) => s,
            Err(e) => {
                // SAFETY: Closing opened device context on allocation error.
                unsafe { (api.close_device)(ctx) };
                return Err(e);
            }
        };

        // SAFETY: `ctx` is a valid opened `ibv_context`.
        let pd = unsafe { (api.alloc_pd)(ctx) };
        if pd.is_null() {
            // SAFETY: Cleaning up opened device context.
            unsafe { (api.close_device)(ctx) };
            bail!("ibv_alloc_pd({}) failed", device.name);
        }

        let access = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
        // SAFETY: `pd` is valid and `slab` remains alive until after `ibv_dereg_mr` in `Drop`.
        let mr = unsafe {
            api.reg_mr_raw(
                pd,
                slab.base_ptr().cast::<c_void>(),
                slab.total_len(),
                access,
            )
        };
        if mr.is_null() {
            // SAFETY: Cleaning up PD and context.
            unsafe {
                (api.dealloc_pd)(pd);
                (api.close_device)(ctx);
            }
            bail!(
                "ibv_reg_mr({}, {} bytes) failed (check memlock ulimit -l)",
                device.name,
                slab.total_len()
            );
        }

        // SAFETY: Creating separate send and receive completion queues on `ctx`.
        let send_cq =
            unsafe { (api.create_cq)(ctx, CQ_DEPTH, ptr::null_mut(), ptr::null_mut(), 0) };
        let recv_cq =
            unsafe { (api.create_cq)(ctx, CQ_DEPTH, ptr::null_mut(), ptr::null_mut(), 0) };
        if send_cq.is_null() || recv_cq.is_null() {
            // SAFETY: Cleaning up allocated verbs objects in reverse order.
            unsafe {
                if !recv_cq.is_null() {
                    (api.destroy_cq)(recv_cq);
                }
                if !send_cq.is_null() {
                    (api.destroy_cq)(send_cq);
                }
                (api.dereg_mr)(mr);
                (api.dealloc_pd)(pd);
                (api.close_device)(ctx);
            }
            bail!("ibv_create_cq({}) failed", device.name);
        }

        let mut init_attr = IbvQpInitAttr {
            qp_context: ptr::null_mut(),
            send_cq,
            recv_cq,
            srq: ptr::null_mut(),
            cap: IbvQpCap {
                max_send_wr: 32,
                max_recv_wr: (RECV_WR_DEPTH * 2) as u32,
                max_send_sge: 1,
                max_recv_sge: 1,
                max_inline_data: 0,
            },
            qp_type: IBV_QPT_RC,
            sq_sig_all: 0,
        };
        // SAFETY: `pd`, `send_cq`, `recv_cq` are valid handles.
        let qp = unsafe { (api.create_qp)(pd, &raw mut init_attr) };
        if qp.is_null() {
            // SAFETY: Cleaning up CQs, MR, PD, context.
            unsafe {
                (api.destroy_cq)(recv_cq);
                (api.destroy_cq)(send_cq);
                (api.dereg_mr)(mr);
                (api.dealloc_pd)(pd);
                (api.close_device)(ctx);
            }
            bail!("ibv_create_qp({}) failed", device.name);
        }

        // SAFETY: `mr` and `qp` are valid non-null pointers returned by `libibverbs`.
        let (lkey, rkey, qpn) = unsafe { ((*mr).lkey, (*mr).rkey, (*qp).qp_num) };
        let psn = generate_initial_psn(qpn);
        let local_info = RdmaQpInfo {
            lid: device.lid,
            qpn,
            psn,
            gid: device.gid,
            rkey,
            vaddr: slab.rx_addr(),
            buf_len: slab.half_len as u32,
        };

        let mut link = Self {
            api,
            device,
            ctx,
            pd,
            mr,
            send_cq,
            recv_cq,
            qp,
            slab,
            local_info,
            remote_info: None,
            lkey,
            wr_counter: 1,
        };

        link.modify_qp_to_init()?;
        Ok(link)
    }

    fn modify_qp_to_init(&mut self) -> Result<()> {
        let mut attr = IbvQpAttr {
            qp_state: IBV_QPS_INIT,
            pkey_index: 0,
            port_num: self.device.port_num,
            qp_access_flags: IBV_ACCESS_LOCAL_WRITE
                | IBV_ACCESS_REMOTE_WRITE
                | IBV_ACCESS_REMOTE_READ,
            ..IbvQpAttr::default()
        };
        let mask = IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS;
        // SAFETY: `self.qp` is a live QP owned by `self`.
        let rc = unsafe { (self.api.modify_qp)(self.qp, &raw mut attr, mask) };
        ensure!(
            rc == 0,
            "ibv_modify_qp({} RESET->INIT) failed with errno {rc}",
            self.device.name
        );
        Ok(())
    }

    /// Transitions the RC QP `INIT -> RTR -> RTS` against `remote` and pre-posts receive WRs
    /// so the endpoint is immediately ready to accept `RDMA_WRITE_WITH_IMM`.
    pub fn connect_qp(&mut self, remote: &RdmaQpInfo) -> Result<()> {
        ensure!(
            remote.buf_len >= 4096,
            "remote RDMA RX slab too small ({} bytes)",
            remote.buf_len
        );

        let use_global = self.device.link_layer == IBV_LINK_LAYER_ETHERNET
            || self.device.link_layer == IBV_LINK_LAYER_THUNDERBOLT
            || remote.lid == 0
            || is_nonzero_gid(&remote.gid);

        let mut rtr = IbvQpAttr {
            qp_state: IBV_QPS_RTR,
            path_mtu: self.device.active_mtu.clamp(1, IBV_MTU_4096),
            dest_qp_num: remote.qpn,
            rq_psn: remote.psn & 0x00FF_FFFF,
            max_dest_rd_atomic: 1,
            min_rnr_timer: 12,
            ah_attr: IbvAhAttr {
                grh: IbvGlobalRoute {
                    dgid: IbvGid { raw: remote.gid },
                    flow_label: 0,
                    sgid_index: self.device.gid_index,
                    hop_limit: 64,
                    traffic_class: 0,
                },
                dlid: remote.lid,
                sl: 0,
                src_path_bits: 0,
                static_rate: 0,
                is_global: u8::from(use_global),
                port_num: self.device.port_num,
            },
            ..IbvQpAttr::default()
        };
        let init_to_rtr_mask = IBV_QP_STATE
            | IBV_QP_AV
            | IBV_QP_PATH_MTU
            | IBV_QP_DEST_QPN
            | IBV_QP_RQ_PSN
            | IBV_QP_MAX_DEST_RD_ATOMIC
            | IBV_QP_MIN_RNR_TIMER;
        // SAFETY: `self.qp` is live and currently in `INIT` state.
        let rc = unsafe { (self.api.modify_qp)(self.qp, &raw mut rtr, init_to_rtr_mask) };
        ensure!(
            rc == 0,
            "ibv_modify_qp({} INIT->RTR, dest_qpn={}) failed with errno {rc}",
            self.device.name,
            remote.qpn
        );

        // Pre-post empty Receive WRs before moving to RTS so incoming RDMA_WRITE_WITH_IMM
        // packets never encounter an empty Receive Queue.
        for _ in 0..RECV_WR_DEPTH {
            self.post_recv_empty()?;
        }

        let mut rts = IbvQpAttr {
            qp_state: IBV_QPS_RTS,
            timeout: 14,
            retry_cnt: 7,
            rnr_retry: 7,
            sq_psn: self.local_info.psn & 0x00FF_FFFF,
            max_rd_atomic: 1,
            ..IbvQpAttr::default()
        };
        let ready_to_send_mask = IBV_QP_STATE
            | IBV_QP_TIMEOUT
            | IBV_QP_RETRY_CNT
            | IBV_QP_RNR_RETRY
            | IBV_QP_SQ_PSN
            | IBV_QP_MAX_QP_RD_ATOMIC;
        // SAFETY: `self.qp` is live and currently in `RTR` state.
        let rc = unsafe { (self.api.modify_qp)(self.qp, &raw mut rts, ready_to_send_mask) };
        ensure!(
            rc == 0,
            "ibv_modify_qp({} RTR->RTS) failed with errno {rc}",
            self.device.name
        );

        self.remote_info = Some(*remote);
        Ok(())
    }

    /// Local HCA / port descriptor.
    #[must_use]
    pub const fn device_info(&self) -> &RdmaDeviceInfo {
        &self.device
    }

    /// Local QP + RX MR bootstrap metadata to send to the peer.
    #[must_use]
    pub const fn local_info(&self) -> &RdmaQpInfo {
        &self.local_info
    }

    /// Connected peer's QP + RX MR metadata, if [`Self::connect_qp`] has succeeded.
    #[must_use]
    pub const fn remote_info(&self) -> Option<&RdmaQpInfo> {
        self.remote_info.as_ref()
    }

    /// Byte capacity of the local TX/RX MR slab (per direction).
    #[must_use]
    pub const fn local_slab_bytes(&self) -> usize {
        self.slab.half_len
    }

    /// Maximum single-shot RDMA write payload supported between local TX and remote RX slabs.
    #[must_use]
    pub fn max_transfer_bytes(&self) -> usize {
        let remote_len = self.remote_info.map_or(0, |r| r.buf_len as usize);
        self.slab.half_len.min(remote_len)
    }

    /// Mutable access to the registered local TX staging buffer.
    #[must_use]
    pub fn tx_slab_mut(&mut self) -> &mut [u8] {
        self.slab.tx_slice_mut()
    }

    /// Read-only access to the registered local RX landing buffer written by the peer.
    #[must_use]
    pub fn rx_slab(&self) -> &[u8] {
        self.slab.rx_slice()
    }

    fn post_recv_empty(&mut self) -> Result<()> {
        let wr_id = self.wr_counter;
        self.wr_counter = self.wr_counter.wrapping_add(1);
        let mut wr = IbvRecvWr {
            wr_id,
            next: ptr::null_mut(),
            sg_list: ptr::null_mut(),
            num_sge: 0,
        };
        let mut bad_wr: *mut IbvRecvWr = ptr::null_mut();
        // SAFETY: `self.qp` is live; zero-SGE recv WR consumes only 32-bit `imm_data`.
        unsafe { IbvApi::post_recv_raw(self.qp, &raw mut wr, &raw mut bad_wr) }
    }

    /// Posts a non-blocking one-sided `RDMA_WRITE_WITH_IMM` from `tx_slab[local_offset..+len]`
    /// directly into the peer's `rx_slab[remote_offset..+len]` with 32-bit immediate value `imm`.
    pub fn post_rdma_write_with_imm(
        &mut self,
        local_offset: usize,
        remote_offset: usize,
        len: usize,
        imm: u32,
    ) -> Result<()> {
        let remote = self
            .remote_info
            .context("RdmaLink::post_rdma_write_with_imm called before connect_qp")?;
        ensure!(
            local_offset.saturating_add(len) <= self.slab.half_len,
            "RDMA TX slice [{local_offset}..+{len}] exceeds local slab ({})",
            self.slab.half_len
        );
        ensure!(
            remote_offset.saturating_add(len) <= remote.buf_len as usize,
            "RDMA RX slice [{remote_offset}..+{len}] exceeds remote slab ({})",
            remote.buf_len
        );

        let wr_id = self.wr_counter;
        self.wr_counter = self.wr_counter.wrapping_add(1);

        let mut sge = IbvSge {
            addr: self.slab.tx_addr().wrapping_add(local_offset as u64),
            length: len as u32,
            lkey: self.lkey,
        };
        let mut wr = IbvSendWr {
            wr_id,
            next: ptr::null_mut(),
            sg_list: if len == 0 {
                ptr::null_mut()
            } else {
                &raw mut sge
            },
            num_sge: c_int::from(len > 0),
            opcode: IBV_WR_RDMA_WRITE_WITH_IMM,
            send_flags: IBV_SEND_SIGNALED,
            imm_data: imm.to_be(),
            wr: IbvSendWrWr {
                rdma: IbvSendWrRdma {
                    remote_addr: remote.vaddr.wrapping_add(remote_offset as u64),
                    rkey: remote.rkey,
                },
            },
            qp_type: 0,
            _tail_union: [0u64; 6],
        };
        let mut bad_wr: *mut IbvSendWr = ptr::null_mut();
        // SAFETY: `self.qp` is in RTS, `sge` points inside the registered MR, and `wr` stays
        // valid for the duration of `post_send`.
        unsafe { IbvApi::post_send_raw(self.qp, &raw mut wr, &raw mut bad_wr) }
    }

    /// Spin-polls the Send CQ until one completion arrives and checks `IBV_WC_SUCCESS`.
    pub fn poll_send_completion(&mut self, timeout: Duration) -> Result<()> {
        let wc = self.poll_cq_spin(self.send_cq, timeout, "send")?;
        ensure!(
            wc.status == IBV_WC_SUCCESS,
            "RDMA send completion error on {}: {} (vendor_err=0x{:x})",
            self.device.name,
            self.api.wc_status_name(wc.status),
            wc.vendor_err
        );
        Ok(())
    }

    /// Performs a synchronous `RDMA_WRITE_WITH_IMM` and waits for its local send completion.
    pub fn rdma_write_with_imm(
        &mut self,
        local_offset: usize,
        remote_offset: usize,
        len: usize,
        imm: u32,
        timeout: Duration,
    ) -> Result<()> {
        self.post_rdma_write_with_imm(local_offset, remote_offset, len, imm)?;
        self.poll_send_completion(timeout)
    }

    /// Spin-polls the Recv CQ for an incoming `RDMA_WRITE_WITH_IMM` completion, immediately
    /// replenishes one Receive WR, and returns `(imm_host_order, byte_len)`.
    pub fn poll_recv_imm(
        &mut self,
        expected_imm: Option<u32>,
        timeout: Duration,
    ) -> Result<(u32, u32)> {
        let wc = self.poll_cq_spin(self.recv_cq, timeout, "recv")?;
        // Replenish RQ slot immediately so the peer never stalls on RNR.
        let replenish = self.post_recv_empty();
        ensure!(
            wc.status == IBV_WC_SUCCESS,
            "RDMA recv completion error on {}: {} (vendor_err=0x{:x})",
            self.device.name,
            self.api.wc_status_name(wc.status),
            wc.vendor_err
        );
        replenish?;
        ensure!(
            (wc.wc_flags & IBV_WC_WITH_IMM) != 0,
            "RDMA recv completion missing IBV_WC_WITH_IMM flag (wc_flags=0x{:x})",
            wc.wc_flags
        );
        let imm = u32::from_be(wc.imm_data);
        if let Some(exp) = expected_imm {
            ensure!(
                imm == exp,
                "RDMA immediate sequence mismatch: got {imm}, expected {exp}"
            );
        }
        Ok((imm, wc.byte_len))
    }

    fn poll_cq_spin(&self, cq: *mut IbvCqHead, timeout: Duration, label: &str) -> Result<IbvWc> {
        let start = Instant::now();
        let mut spins: u32 = 0;
        let mut wc = IbvWc::default();
        loop {
            // SAFETY: `cq` is a valid CQ owned by `self`; `wc` is valid stack storage.
            let n = unsafe { IbvApi::poll_cq_raw(cq, 1, &raw mut wc) }?;
            if n > 0 {
                return Ok(wc);
            }
            spins = spins.wrapping_add(1);
            if spins < CQ_SPIN_YIELD_ITERS {
                std::hint::spin_loop();
            } else {
                if start.elapsed() >= timeout {
                    bail!(
                        "RDMA {label} CQ poll timed out after {:.2}s on {}",
                        timeout.as_secs_f64(),
                        self.device.name
                    );
                }
                std::thread::yield_now();
                spins = 0;
            }
        }
    }
}

impl Drop for RdmaLink {
    fn drop(&mut self) {
        // Destroy verbs objects strictly in reverse dependency order BEFORE `self.slab` and
        // `self.api` drop!
        // SAFETY: Each pointer is non-null and uniquely owned by `self`.
        unsafe {
            let _ = (self.api.destroy_qp)(self.qp);
            let _ = (self.api.destroy_cq)(self.recv_cq);
            let _ = (self.api.destroy_cq)(self.send_cq);
            let _ = (self.api.dereg_mr)(self.mr);
            let _ = (self.api.dealloc_pd)(self.pd);
            let _ = (self.api.close_device)(self.ctx);
        }
    }
}

// ============================================================================
// RdmaStageTransport (Control TCP + RDMA_WRITE_WITH_IMM Activation Slab)
// ============================================================================

/// Pipeline stage transport combining a `TCP_NODELAY` control channel with a one-sided
/// `RDMA_WRITE_WITH_IMM` activation data plane.
///
/// Control RPCs (`Hello`, `ResetSlot`, `SaveSnapshot`, `RestoreSnapshot`, `EvictSnapshot`,
/// `Shutdown`) and small metadata headers flow over TCP while `ForwardChunk` hidden activation
/// slabs (`HiddenBf16` / `HiddenFp8`) are transferred directly through pre-registered RDMA
/// Memory Regions.
pub struct RdmaStageTransport {
    stream: TcpStream,
    handshake: StageHandshake,
    link: RdmaLink,
    frame_buf: Vec<u8>,
    seq: u32,
    shut_down: bool,
}

enum RdmaUpgradeOutcome {
    Upgraded(Box<RdmaStageTransport>),
    Fallback {
        err: anyhow::Error,
        stream: TcpStream,
        handshake: StageHandshake,
        frame_buf: Vec<u8>,
    },
}

impl RdmaStageTransport {
    /// Connects to a remote stage worker at `addr`, performs the TCP `Hello` + `RdmaHandshake` +
    /// `RdmaReady` QP bootstrap, and returns a live [`RdmaStageTransport`].
    pub fn connect(addr: impl ToSocketAddrs) -> Result<Self> {
        let mut stream = TcpStream::connect(addr).context("connecting to RDMA stage worker")?;
        stream
            .set_nodelay(true)
            .context("enabling TCP_NODELAY on RDMA control socket")?;
        let mut frame_buf = Vec::with_capacity(4096);
        write_frame(&mut stream, &mut frame_buf, Opcode::Hello, &[])?;
        let resp_payload = read_ok_response(&mut stream)?;
        let mut reader = ByteReader::new(&resp_payload);
        let handshake = StageHandshake::decode_from(&mut reader)?;
        reader.ensure_eof()?;

        match Self::try_upgrade_connected(stream, handshake, frame_buf) {
            RdmaUpgradeOutcome::Upgraded(transport) => Ok(*transport),
            RdmaUpgradeOutcome::Fallback { err, .. } => Err(err),
        }
    }

    /// Returns metadata for the local RDMA HCA backing this transport.
    #[must_use]
    pub const fn device_info(&self) -> &RdmaDeviceInfo {
        self.link.device_info()
    }

    fn try_upgrade_connected(
        mut stream: TcpStream,
        handshake: StageHandshake,
        mut frame_buf: Vec<u8>,
    ) -> RdmaUpgradeOutcome {
        let slab_bytes = configured_slab_bytes();
        let mut link = match RdmaLink::open(slab_bytes) {
            Ok(l) => l,
            Err(err) => {
                return RdmaUpgradeOutcome::Fallback {
                    err,
                    stream,
                    handshake,
                    frame_buf,
                };
            }
        };

        let local_bytes = link.local_info().encode();
        if let Err(e) = write_frame(
            &mut stream,
            &mut frame_buf,
            Opcode::RdmaHandshake,
            &local_bytes,
        ) {
            return RdmaUpgradeOutcome::Fallback {
                err: e.context("sending RdmaHandshake over control TCP"),
                stream,
                handshake,
                frame_buf,
            };
        }

        let peer_resp = match read_ok_response(&mut stream) {
            Ok(bytes) => bytes,
            Err(e) => {
                return RdmaUpgradeOutcome::Fallback {
                    err: e.context("peer declined RdmaHandshake"),
                    stream,
                    handshake,
                    frame_buf,
                };
            }
        };

        let remote_info = match RdmaQpInfo::decode(&peer_resp) {
            Ok(info) => info,
            Err(err) => {
                return RdmaUpgradeOutcome::Fallback {
                    err,
                    stream,
                    handshake,
                    frame_buf,
                };
            }
        };

        if let Err(err) = link.connect_qp(&remote_info) {
            return RdmaUpgradeOutcome::Fallback {
                err,
                stream,
                handshake,
                frame_buf,
            };
        }

        if let Err(e) = write_frame(&mut stream, &mut frame_buf, Opcode::RdmaReady, &[])
            .and_then(|()| read_ok_response(&mut stream).map(|_| ()))
        {
            return RdmaUpgradeOutcome::Fallback {
                err: e.context("completing RdmaReady barrier"),
                stream,
                handshake,
                frame_buf,
            };
        }

        RdmaUpgradeOutcome::Upgraded(Box::new(Self {
            stream,
            handshake,
            link,
            frame_buf,
            seq: 1,
            shut_down: false,
        }))
    }

    fn next_seq(&mut self) -> u32 {
        let s = self.seq;
        self.seq = self.seq.wrapping_add(1).max(1);
        s
    }

    fn control_rpc(&mut self, opcode: Opcode, payload: &[u8]) -> Result<Vec<u8>> {
        ensure!(!self.shut_down, "RdmaStageTransport already shut down");
        write_frame(&mut self.stream, &mut self.frame_buf, opcode, payload)?;
        read_ok_response(&mut self.stream)
    }
}

fn connect_stage_auto(addr: impl ToSocketAddrs) -> Result<Box<dyn StageTransport>> {
    let mut stream = TcpStream::connect(addr).context("connecting to pipeline stage worker")?;
    stream
        .set_nodelay(true)
        .context("enabling TCP_NODELAY on stage transport")?;
    let peer_label = stream
        .peer_addr()
        .map_or_else(|_| "<peer>".to_owned(), |a| a.to_string());
    let mut frame_buf = Vec::with_capacity(4096);
    write_frame(&mut stream, &mut frame_buf, Opcode::Hello, &[])?;
    let resp_payload = read_ok_response(&mut stream)?;
    let mut reader = ByteReader::new(&resp_payload);
    let handshake = StageHandshake::decode_from(&mut reader)?;
    reader.ensure_eof()?;

    let local_devices = probe_rdma_devices();
    let has_active_local = local_devices.iter().any(|d| d.active);
    if !has_active_local {
        eprintln!(
            "siphon pp-transport auto ({peer_label}): no active local RDMA HCA; using TCP transport"
        );
        return Ok(Box::new(TcpStageTransport::from_connected(
            stream, handshake, frame_buf,
        )));
    }

    match RdmaStageTransport::try_upgrade_connected(stream, handshake, frame_buf) {
        RdmaUpgradeOutcome::Upgraded(rdma) => {
            eprintln!(
                "siphon pp-transport auto ({peer_label}): RDMA active via {} ({}, port {}, slab {} MiB)",
                rdma.device_info().name,
                rdma.device_info().link_layer_name(),
                rdma.device_info().port_num,
                rdma.link.max_transfer_bytes() / (1024 * 1024),
            );
            Ok(rdma)
        }
        RdmaUpgradeOutcome::Fallback {
            err,
            stream,
            handshake,
            frame_buf,
        } => {
            eprintln!(
                "siphon pp-transport auto ({peer_label}): RDMA unavailable ({err:#}); falling back to TCP"
            );
            Ok(Box::new(TcpStageTransport::from_connected(
                stream, handshake, frame_buf,
            )))
        }
    }
}

impl StageTransport for RdmaStageTransport {
    fn handshake(&self) -> &StageHandshake {
        &self.handshake
    }

    fn forward_chunk(
        &mut self,
        input: StageForwardInput,
        n_toks: usize,
        kv_mode: &OwnedKvAddressing,
        compute_logits: bool,
        all_rows_logits: bool,
        run_argmax: bool,
        output_format: ActivationWireFormat,
    ) -> Result<StageForwardOutput> {
        ensure!(!self.shut_down, "RdmaStageTransport already shut down");

        let max_rdma = self.link.max_transfer_bytes();
        let expected_out_bytes = if self.handshake.stage.has_lm_head {
            0
        } else {
            let h = self.handshake.hidden;
            match output_format {
                ActivationWireFormat::Bf16 => n_toks * h * 2,
                ActivationWireFormat::Fp8E4m3 => n_toks * 4 + n_toks * h,
            }
        };
        let want_rdma_output =
            !self.handshake.stage.has_lm_head && expected_out_bytes <= self.link.local_slab_bytes();

        let mut payload = Vec::with_capacity(96);
        write_u32(&mut payload, n_toks as u32);
        let flags = u8::from(compute_logits)
            | (u8::from(all_rows_logits) << 1)
            | (u8::from(run_argmax) << 2)
            | (u8::from(want_rdma_output) << 3);
        payload.push(flags);
        payload.push(output_format as u8);
        kv_mode.encode_into(&mut payload);

        let mut posted_rdma_send = false;
        match &input {
            StageForwardInput::Hidden { format, data } if data.len() <= max_rdma => {
                let seq = self.next_seq();
                let byte_len = data.len();
                self.link.tx_slab_mut()[..byte_len].copy_from_slice(data);
                self.link.post_rdma_write_with_imm(0, 0, byte_len, seq)?;
                posted_rdma_send = true;
                payload.push(WIRE_INPUT_RDMA_HIDDEN);
                payload.push(*format as u8);
                write_u32(&mut payload, byte_len as u32);
                write_u32(&mut payload, seq);
            }
            _ => {
                encode_forward_input(&input, &mut payload);
            }
        }

        write_frame(
            &mut self.stream,
            &mut self.frame_buf,
            Opcode::ForwardChunkRdma,
            &payload,
        )?;
        if posted_rdma_send {
            self.link.poll_send_completion(RDMA_POLL_TIMEOUT)?;
        }

        let resp = read_ok_response(&mut self.stream)?;
        let mut r = ByteReader::new(&resp);
        if resp.first().copied() == Some(WIRE_OUTPUT_RDMA_HIDDEN) {
            let _tag = r.read_u8()?;
            let format = ActivationWireFormat::from_u8(r.read_u8()?)?;
            let byte_len = r.read_u32()? as usize;
            let resp_seq = r.read_u32()?;
            r.ensure_eof()?;

            ensure!(
                byte_len <= self.link.local_slab_bytes(),
                "RDMA response byte_len {byte_len} exceeds local RX slab {}",
                self.link.local_slab_bytes()
            );
            let (_, landed_len) = self.link.poll_recv_imm(Some(resp_seq), RDMA_POLL_TIMEOUT)?;
            ensure!(
                landed_len as usize == byte_len || byte_len == 0,
                "RDMA recv byte_len {landed_len} != expected {byte_len}"
            );
            let data = self.link.rx_slab()[..byte_len].to_vec();
            return Ok(StageForwardOutput::Hidden { format, data });
        }

        let out = decode_forward_output(&mut r)?;
        r.ensure_eof()?;
        Ok(out)
    }

    fn reset_slot(&mut self, slot: usize) -> Result<()> {
        let mut payload = Vec::with_capacity(4);
        write_u32(&mut payload, slot as u32);
        let _ = self.control_rpc(Opcode::ResetSlot, &payload)?;
        Ok(())
    }

    fn save_snapshot(&mut self, slot: usize, snap_id: u64) -> Result<()> {
        let mut payload = Vec::with_capacity(12);
        write_u32(&mut payload, slot as u32);
        write_u64(&mut payload, snap_id);
        let _ = self.control_rpc(Opcode::SaveSnapshot, &payload)?;
        Ok(())
    }

    fn restore_snapshot(&mut self, slot: usize, snap_id: u64) -> Result<()> {
        let mut payload = Vec::with_capacity(12);
        write_u32(&mut payload, slot as u32);
        write_u64(&mut payload, snap_id);
        let _ = self.control_rpc(Opcode::RestoreSnapshot, &payload)?;
        Ok(())
    }

    fn evict_snapshot(&mut self, slot: usize, snap_id: u64) -> Result<()> {
        let mut payload = Vec::with_capacity(12);
        write_u32(&mut payload, slot as u32);
        write_u64(&mut payload, snap_id);
        let _ = self.control_rpc(Opcode::EvictSnapshot, &payload)?;
        Ok(())
    }

    fn shutdown(&mut self) -> Result<()> {
        if !self.shut_down {
            self.shut_down = true;
            let _ = write_frame(&mut self.stream, &mut self.frame_buf, Opcode::Shutdown, &[]);
            let _ = read_ok_response(&mut self.stream);
        }
        Ok(())
    }
}

impl Drop for RdmaStageTransport {
    fn drop(&mut self) {
        let _ = self.shutdown();
    }
}

// ============================================================================
// RDMA-Aware Stage Worker Server
// ============================================================================

/// Accepts one coordinator session on `listener` and serves stage RPCs over TCP or RDMA
/// according to `mode`.
#[expect(
    clippy::needless_pass_by_value,
    reason = "worker entrypoint takes ownership of the bound TcpListener for its session lifetime"
)]
pub fn serve_rdma_stage_worker<B: DecoderBackend>(
    listener: TcpListener,
    backend: B,
    mode: RdmaTransport,
) -> Result<()> {
    validate_worker_transport_mode(mode)?;
    let mut state = StageWorkerState::new(backend);
    let (stream, _peer) = listener
        .accept()
        .context("accepting stage coordinator connection")?;
    let _ = serve_stage_session(stream, &mut state, mode)?;
    Ok(())
}

/// Accepts sequential coordinator sessions on `listener` until an explicit `Shutdown` opcode
/// is received, supporting both pure TCP and dynamic `libibverbs` RDMA upgrades per `mode`.
#[expect(
    clippy::needless_pass_by_value,
    reason = "worker entrypoint takes ownership of the bound TcpListener for its server lifetime"
)]
pub fn serve_rdma_stage_worker_forever<B: DecoderBackend>(
    listener: TcpListener,
    backend: B,
    mode: RdmaTransport,
) -> Result<()> {
    validate_worker_transport_mode(mode)?;
    let mut state = StageWorkerState::new(backend);
    loop {
        let (stream, _peer) = listener
            .accept()
            .context("accepting stage coordinator connection")?;
        let requested_shutdown = serve_stage_session(stream, &mut state, mode)?;
        if requested_shutdown {
            return Ok(());
        }
        state.snapshots.clear();
    }
}

fn validate_worker_transport_mode(mode: RdmaTransport) -> Result<()> {
    if mode == RdmaTransport::Rdma {
        let devices = probe_rdma_devices();
        ensure!(
            devices.iter().any(|d| d.active),
            "--pp-transport rdma requested on worker, but no active libibverbs RDMA HCA was found \
             (discovered {} device(s))",
            devices.len()
        );
    }
    Ok(())
}

#[expect(
    clippy::too_many_lines,
    reason = "single unified RPC dispatch loop handling both TCP and RDMA data-plane opcodes"
)]
fn serve_stage_session<B: DecoderBackend>(
    mut stream: TcpStream,
    state: &mut StageWorkerState<B>,
    mode: RdmaTransport,
) -> Result<bool> {
    stream
        .set_nodelay(true)
        .context("enabling TCP_NODELAY on stage worker socket")?;
    let mut write_buf = Vec::with_capacity(4096);
    let mut resp_payload = Vec::with_capacity(4096);
    let mut rdma_link: Option<RdmaLink> = None;
    let mut resp_seq: u32 = 1;

    loop {
        let Some((opcode, payload)) = read_frame_or_eof(&mut stream)? else {
            return Ok(false);
        };
        resp_payload.clear();
        let dispatch_res: Result<bool> = match opcode {
            Opcode::Hello => {
                state.handshake.encode_into(&mut resp_payload);
                Ok(false)
            }
            Opcode::RdmaHandshake => (|| -> Result<bool> {
                ensure!(
                    mode != RdmaTransport::Tcp,
                    "worker is configured with --pp-transport tcp"
                );
                let client_info = RdmaQpInfo::decode(&payload)?;
                let mut link = RdmaLink::open(configured_slab_bytes())?;
                link.connect_qp(&client_info)?;
                resp_payload.extend_from_slice(&link.local_info().encode());
                rdma_link = Some(link);
                Ok(false)
            })(),
            Opcode::RdmaReady => {
                ensure!(
                    rdma_link.is_some(),
                    "RdmaReady received before RdmaHandshake"
                );
                Ok(false)
            }
            Opcode::ForwardChunk => (|| -> Result<bool> {
                ensure!(
                    mode != RdmaTransport::Rdma,
                    "worker requires --pp-transport rdma (plain TCP ForwardChunk rejected)"
                );
                let mut r = ByteReader::new(&payload);
                let n_toks = r.read_u32()? as usize;
                let flags = r.read_u8()?;
                let compute_logits = (flags & 1) != 0;
                let all_rows_logits = (flags & 2) != 0;
                let run_argmax = (flags & 4) != 0;
                let output_format = ActivationWireFormat::from_u8(r.read_u8()?)?;
                let kv_mode = OwnedKvAddressing::decode_from(&mut r)?;
                let input = decode_forward_input(&mut r)?;
                r.ensure_eof()?;

                let out = state.handle_forward(
                    input,
                    n_toks,
                    &kv_mode,
                    compute_logits,
                    all_rows_logits,
                    run_argmax,
                    output_format,
                )?;
                encode_forward_output(&out, &mut resp_payload);
                Ok(false)
            })(),
            Opcode::ForwardChunkRdma => (|| -> Result<bool> {
                let link = rdma_link
                    .as_mut()
                    .context("ForwardChunkRdma received without active RDMA link")?;
                let mut r = ByteReader::new(&payload);
                let n_toks = r.read_u32()? as usize;
                let flags = r.read_u8()?;
                let compute_logits = (flags & 1) != 0;
                let all_rows_logits = (flags & 2) != 0;
                let run_argmax = (flags & 4) != 0;
                let want_rdma_output = (flags & 8) != 0;
                let output_format = ActivationWireFormat::from_u8(r.read_u8()?)?;
                let kv_mode = OwnedKvAddressing::decode_from(&mut r)?;

                // Peek input tag: 2 = RDMA RX slab, 0/1 = inline fallback.
                let tag = r.read_u8()?;
                if tag == WIRE_INPUT_RDMA_HIDDEN {
                    let format = ActivationWireFormat::from_u8(r.read_u8()?)?;
                    let byte_len = r.read_u32()? as usize;
                    let req_seq = r.read_u32()?;
                    r.ensure_eof()?;

                    ensure!(
                        byte_len <= link.local_slab_bytes(),
                        "RDMA request byte_len {byte_len} exceeds worker RX slab {}",
                        link.local_slab_bytes()
                    );
                    let (_, landed_len) = link.poll_recv_imm(Some(req_seq), RDMA_POLL_TIMEOUT)?;
                    ensure!(
                        landed_len as usize == byte_len || byte_len == 0,
                        "RDMA worker recv byte_len {landed_len} != expected {byte_len}"
                    );
                    state.handle_forward_borrowed_hidden(
                        format,
                        &link.rx_slab()[..byte_len],
                        n_toks,
                        &kv_mode,
                        compute_logits,
                        all_rows_logits,
                        run_argmax,
                    )?;
                } else {
                    // Re-decode inline input starting from the tag byte we just read.
                    let input = match tag {
                        0 => {
                            let n = r.read_u32()? as usize;
                            let raw =
                                r.read_bytes(n.checked_mul(4).context("token count overflow")?)?;
                            let toks = raw
                                .as_chunks::<4>()
                                .0
                                .iter()
                                .map(|c| u32::from_le_bytes(*c))
                                .collect();
                            StageForwardInput::Tokens(toks)
                        }
                        1 => {
                            let format = ActivationWireFormat::from_u8(r.read_u8()?)?;
                            let len = r.read_u32()? as usize;
                            let data = r.read_bytes(len)?.to_vec();
                            StageForwardInput::Hidden { format, data }
                        }
                        other => bail!("invalid ForwardChunkRdma input tag {other}"),
                    };
                    r.ensure_eof()?;

                    match input {
                        StageForwardInput::Tokens(tokens) => {
                            state.backend.forward_hidden_chunk(
                                StageInput::Tokens(&tokens),
                                n_toks,
                                kv_mode.as_borrowed(),
                                compute_logits,
                                all_rows_logits,
                                run_argmax,
                            )?;
                        }
                        StageForwardInput::Hidden { format, data } => {
                            state.handle_forward_borrowed_hidden(
                                format,
                                &data,
                                n_toks,
                                &kv_mode,
                                compute_logits,
                                all_rows_logits,
                                run_argmax,
                            )?;
                        }
                    }
                }

                if state.handshake.stage.has_lm_head {
                    let out = if compute_logits {
                        let rows = if all_rows_logits { n_toks } else { 1 };
                        if run_argmax {
                            StageForwardOutput::ArgmaxU32(state.backend.read_argmax(rows)?)
                        } else {
                            StageForwardOutput::LogitsF32(state.backend.read_logits(rows)?)
                        }
                    } else {
                        StageForwardOutput::Done
                    };
                    encode_forward_output(&out, &mut resp_payload);
                    return Ok(false);
                }

                let h = state.handshake.hidden;
                let bf16_bytes = n_toks * h * 2;
                let max_rdma = link.max_transfer_bytes();

                match output_format {
                    ActivationWireFormat::Bf16 if want_rdma_output && bf16_bytes <= max_rdma => {
                        // Zero-copy: read backend hidden BF16 directly into registered TX MR slab.
                        state
                            .backend
                            .read_hidden_bf16(n_toks, &mut link.tx_slab_mut()[..bf16_bytes])?;
                        let seq = resp_seq;
                        resp_seq = resp_seq.wrapping_add(1).max(1);
                        link.rdma_write_with_imm(0, 0, bf16_bytes, seq, RDMA_POLL_TIMEOUT)?;
                        resp_payload.push(WIRE_OUTPUT_RDMA_HIDDEN);
                        resp_payload.push(ActivationWireFormat::Bf16 as u8);
                        write_u32(&mut resp_payload, bf16_bytes as u32);
                        write_u32(&mut resp_payload, seq);
                    }
                    ActivationWireFormat::Fp8E4m3 => {
                        if state.hidden_scratch.len() < bf16_bytes {
                            state.hidden_scratch.resize(bf16_bytes, 0);
                        }
                        state
                            .backend
                            .read_hidden_bf16(n_toks, &mut state.hidden_scratch[..bf16_bytes])?;
                        let fp8 = quantize_bf16_to_fp8_e4m3_rows(
                            &state.hidden_scratch[..bf16_bytes],
                            n_toks,
                            h,
                        )?;
                        if want_rdma_output && fp8.len() <= max_rdma {
                            link.tx_slab_mut()[..fp8.len()].copy_from_slice(&fp8);
                            let seq = resp_seq;
                            resp_seq = resp_seq.wrapping_add(1).max(1);
                            link.rdma_write_with_imm(0, 0, fp8.len(), seq, RDMA_POLL_TIMEOUT)?;
                            resp_payload.push(WIRE_OUTPUT_RDMA_HIDDEN);
                            resp_payload.push(ActivationWireFormat::Fp8E4m3 as u8);
                            write_u32(&mut resp_payload, fp8.len() as u32);
                            write_u32(&mut resp_payload, seq);
                        } else {
                            let out = StageForwardOutput::Hidden {
                                format: ActivationWireFormat::Fp8E4m3,
                                data: fp8,
                            };
                            encode_forward_output(&out, &mut resp_payload);
                        }
                    }
                    ActivationWireFormat::Bf16 => {
                        if state.hidden_scratch.len() < bf16_bytes {
                            state.hidden_scratch.resize(bf16_bytes, 0);
                        }
                        state
                            .backend
                            .read_hidden_bf16(n_toks, &mut state.hidden_scratch[..bf16_bytes])?;
                        let out = StageForwardOutput::Hidden {
                            format: ActivationWireFormat::Bf16,
                            data: state.hidden_scratch[..bf16_bytes].to_vec(),
                        };
                        encode_forward_output(&out, &mut resp_payload);
                    }
                }
                Ok(false)
            })(),
            Opcode::ResetSlot => (|| -> Result<bool> {
                let mut r = ByteReader::new(&payload);
                let slot = r.read_u32()? as usize;
                r.ensure_eof()?;
                state.handle_reset_slot(slot);
                Ok(false)
            })(),
            Opcode::SaveSnapshot => (|| -> Result<bool> {
                let mut r = ByteReader::new(&payload);
                let slot = r.read_u32()? as usize;
                let snap_id = r.read_u64()?;
                r.ensure_eof()?;
                state.handle_save_snapshot(slot, snap_id)?;
                Ok(false)
            })(),
            Opcode::RestoreSnapshot => (|| -> Result<bool> {
                let mut r = ByteReader::new(&payload);
                let slot = r.read_u32()? as usize;
                let snap_id = r.read_u64()?;
                r.ensure_eof()?;
                state.handle_restore_snapshot(slot, snap_id)?;
                Ok(false)
            })(),
            Opcode::EvictSnapshot => (|| -> Result<bool> {
                let mut r = ByteReader::new(&payload);
                let slot = r.read_u32()? as usize;
                let snap_id = r.read_u64()?;
                r.ensure_eof()?;
                state.handle_evict_snapshot(slot, snap_id);
                Ok(false)
            })(),
            Opcode::Shutdown => Ok(true),
            Opcode::RespOk | Opcode::RespErr => {
                Err(anyhow!("unexpected response opcode {opcode:?} from client"))
            }
        };

        match dispatch_res {
            Ok(should_shutdown) => {
                write_frame(&mut stream, &mut write_buf, Opcode::RespOk, &resp_payload)?;
                if should_shutdown {
                    return Ok(true);
                }
            }
            Err(err) => {
                let msg = format!("{err:#}");
                write_frame(&mut stream, &mut write_buf, Opcode::RespErr, msg.as_bytes())?;
            }
        }
    }
}

// ============================================================================
// Multi-Node RDMA BF16 AllReduce Helper (2-node Swap + N-node Ring)
// ============================================================================

/// Internal chunk-exchange abstraction implemented by [`RdmaLink`] (hardware RDMA) and mock
/// in-memory channels in unit tests so the exact AllReduce state machine is verified bit-for-bit.
trait RdmaChunkExchange {
    /// Maximum payload bytes per ping-pong slot (`<= slab_bytes / 2`).
    fn slot_capacity_bytes(&self) -> usize;

    /// Posts a non-blocking `RDMA_WRITE_WITH_IMM` of `data` into the peer's ping-pong `slot` (0 or 1).
    fn post_send_slot(&mut self, slot: usize, data: &[u8], seq: u32) -> Result<()>;

    /// Waits for the local send posted to `slot` to complete.
    fn wait_send_done(&mut self) -> Result<()>;

    /// Waits for `len` bytes to land in our local RX ping-pong `slot` with immediate value `seq`
    /// and invokes `f` with the received byte slice.
    fn wait_recv_slot<R>(
        &mut self,
        slot: usize,
        expected_len: usize,
        seq: u32,
        f: impl FnOnce(&[u8]) -> R,
    ) -> Result<R>;
}

impl RdmaChunkExchange for RdmaLink {
    fn slot_capacity_bytes(&self) -> usize {
        self.max_transfer_bytes() / 2
    }

    fn post_send_slot(&mut self, slot: usize, data: &[u8], seq: u32) -> Result<()> {
        let slot_cap = self.slot_capacity_bytes();
        let off = (slot & 1) * slot_cap;
        self.tx_slab_mut()[off..off + data.len()].copy_from_slice(data);
        self.post_rdma_write_with_imm(off, off, data.len(), seq)
    }

    fn wait_send_done(&mut self) -> Result<()> {
        self.poll_send_completion(RDMA_POLL_TIMEOUT)
    }

    fn wait_recv_slot<R>(
        &mut self,
        slot: usize,
        expected_len: usize,
        seq: u32,
        f: impl FnOnce(&[u8]) -> R,
    ) -> Result<R> {
        let slot_cap = self.slot_capacity_bytes();
        let off = (slot & 1) * slot_cap;
        let (_, landed) = self.poll_recv_imm(Some(seq), RDMA_POLL_TIMEOUT)?;
        ensure!(
            landed as usize == expected_len || expected_len == 0,
            "RDMA AllReduce recv byte_len {landed} != expected {expected_len}"
        );
        Ok(f(&self.rx_slab()[off..off + expected_len]))
    }
}

enum AllReduceTopology<L> {
    Single,
    TwoNode { peer: L },
    Ring { prev: L, next: L },
}

/// Multi-node BF16 AllReduce collective over one-sided `RDMA_WRITE_WITH_IMM`.
///
/// - **2 nodes** (e.g. dual DGX Spark ConnectX-7 or dual Mac Studio TB5): direct full-duplex
///   swap-and-sum in 1 RDMA round-trip per chunk.
/// - **N > 2 nodes**: bandwidth-optimal ring reduce-scatter (`N - 1` steps) followed by ring
///   all-gather (`N - 1` steps).
/// - Both paths use race-free 2-slot ping-pong offsets inside the registered RX/TX MR slabs so
///   adjacent chunks/rounds never overwrite unread receiver data.
pub struct RdmaAllReduce {
    rank: usize,
    world_size: usize,
    topo: AllReduceTopology<RdmaLink>,
    seq: u32,
    tx_scratch: Vec<u8>,
}

impl RdmaAllReduce {
    /// Creates a no-op single-rank collective (`world_size == 1`).
    #[must_use]
    pub const fn single() -> Self {
        Self {
            rank: 0,
            world_size: 1,
            topo: AllReduceTopology::Single,
            seq: 1,
            tx_scratch: Vec::new(),
        }
    }

    /// Creates a 2-node direct swap-and-sum AllReduce collective (`rank` in `0..2`).
    pub fn new_two_node(rank: usize, peer: RdmaLink) -> Result<Self> {
        ensure!(
            rank < 2,
            "two-node RdmaAllReduce rank must be 0 or 1, got {rank}"
        );
        ensure!(
            peer.remote_info().is_some(),
            "RdmaAllReduce peer RdmaLink must be connected via connect_qp"
        );
        Ok(Self {
            rank,
            world_size: 2,
            topo: AllReduceTopology::TwoNode { peer },
            seq: 1,
            tx_scratch: Vec::new(),
        })
    }

    /// Creates an `N`-node ring AllReduce collective (`world_size >= 2`, `rank < world_size`),
    /// where `prev` connects to `(rank + N - 1) % N` and `next` connects to `(rank + 1) % N`.
    pub fn new_ring(
        rank: usize,
        world_size: usize,
        prev: RdmaLink,
        next: RdmaLink,
    ) -> Result<Self> {
        ensure!(
            world_size >= 2,
            "ring RdmaAllReduce requires world_size >= 2, got {world_size}"
        );
        ensure!(
            rank < world_size,
            "ring RdmaAllReduce rank {rank} >= world_size {world_size}"
        );
        ensure!(
            prev.remote_info().is_some() && next.remote_info().is_some(),
            "ring RdmaAllReduce prev and next RdmaLinks must be connected via connect_qp"
        );
        Ok(Self {
            rank,
            world_size,
            topo: AllReduceTopology::Ring { prev, next },
            seq: 1,
            tx_scratch: Vec::new(),
        })
    }

    /// This node's rank (`0..world_size`).
    #[must_use]
    pub const fn rank(&self) -> usize {
        self.rank
    }

    /// Total participating nodes in the collective.
    #[must_use]
    pub const fn world_size(&self) -> usize {
        self.world_size
    }

    /// Performs an in-place BF16 sum AllReduce across all ranks using FP32 accumulation.
    pub fn all_reduce_bf16_in_place(&mut self, buf: &mut [u16]) -> Result<()> {
        run_all_reduce_bf16_in_place(
            self.rank,
            self.world_size,
            &mut self.topo,
            &mut self.seq,
            &mut self.tx_scratch,
            buf,
        )
    }
}

fn bf16_slice_to_le_bytes(src: &[u16], dst: &mut Vec<u8>) {
    dst.clear();
    dst.reserve(src.len() * 2);
    for &bits in src {
        dst.extend_from_slice(&bits.to_le_bytes());
    }
}

fn bf16_add_le_bytes_in_place(dst: &mut [u16], rhs_le_bytes: &[u8]) {
    debug_assert_eq!(dst.len() * 2, rhs_le_bytes.len());
    for (d, ch) in dst.iter_mut().zip(rhs_le_bytes.as_chunks::<2>().0) {
        let sum = bf16_to_f32(*d) + bf16_to_f32(u16::from_le_bytes(*ch));
        *d = f32_to_bf16(sum);
    }
}

fn bf16_copy_from_le_bytes(dst: &mut [u16], src_le_bytes: &[u8]) {
    debug_assert_eq!(dst.len() * 2, src_le_bytes.len());
    for (d, ch) in dst.iter_mut().zip(src_le_bytes.as_chunks::<2>().0) {
        *d = u16::from_le_bytes(*ch);
    }
}

fn segment_bounds(total_elems: usize, world_size: usize, seg: usize) -> (usize, usize) {
    let base = total_elems / world_size;
    let rem = total_elems % world_size;
    let start = seg * base + seg.min(rem);
    let len = base + usize::from(seg < rem);
    (start, start + len)
}

fn run_all_reduce_bf16_in_place<L: RdmaChunkExchange>(
    rank: usize,
    world_size: usize,
    topo: &mut AllReduceTopology<L>,
    seq: &mut u32,
    tx_scratch: &mut Vec<u8>,
    buf: &mut [u16],
) -> Result<()> {
    if buf.is_empty() || world_size <= 1 {
        return Ok(());
    }

    match topo {
        AllReduceTopology::Single => Ok(()),
        AllReduceTopology::TwoNode { peer } => {
            let max_chunk_elems = (peer.slot_capacity_bytes() / 2).max(1);
            let mut offset = 0usize;
            let mut slot = 0usize;
            while offset < buf.len() {
                let end = (offset + max_chunk_elems).min(buf.len());
                let chunk = &mut buf[offset..end];
                let byte_len = chunk.len() * 2;
                let cur_seq = *seq;
                *seq = seq.wrapping_add(1).max(1);

                bf16_slice_to_le_bytes(chunk, tx_scratch);
                peer.post_send_slot(slot, tx_scratch, cur_seq)?;
                peer.wait_recv_slot(slot, byte_len, cur_seq, |rx_bytes| {
                    bf16_add_le_bytes_in_place(chunk, rx_bytes);
                })?;
                peer.wait_send_done()?;

                offset = end;
                slot ^= 1;
            }
            Ok(())
        }
        AllReduceTopology::Ring { prev, next } => {
            let max_chunk_elems =
                (prev.slot_capacity_bytes().min(next.slot_capacity_bytes()) / 2).max(1);
            let mut slot = 0usize;

            // Phase 1: Ring Reduce-Scatter (world_size - 1 steps).
            for step in 0..(world_size - 1) {
                let send_seg = (rank + world_size - step) % world_size;
                let recv_seg = (rank + world_size - step - 1) % world_size;
                let (s_start, s_end) = segment_bounds(buf.len(), world_size, send_seg);
                let (r_start, r_end) = segment_bounds(buf.len(), world_size, recv_seg);
                let s_len = s_end - s_start;
                let r_len = r_end - r_start;
                let rounds = s_len.max(r_len).div_ceil(max_chunk_elems);

                for c in 0..rounds {
                    let s_lo = s_start + (c * max_chunk_elems).min(s_len);
                    let s_hi = s_start + ((c + 1) * max_chunk_elems).min(s_len);
                    let r_lo = r_start + (c * max_chunk_elems).min(r_len);
                    let r_hi = r_start + ((c + 1) * max_chunk_elems).min(r_len);
                    let cur_seq = *seq;
                    *seq = seq.wrapping_add(1).max(1);

                    bf16_slice_to_le_bytes(&buf[s_lo..s_hi], tx_scratch);
                    next.post_send_slot(slot, tx_scratch, cur_seq)?;
                    prev.wait_recv_slot(slot, (r_hi - r_lo) * 2, cur_seq, |rx_bytes| {
                        bf16_add_le_bytes_in_place(&mut buf[r_lo..r_hi], rx_bytes);
                    })?;
                    next.wait_send_done()?;
                    slot ^= 1;
                }
            }

            // Phase 2: Ring All-Gather (world_size - 1 steps).
            for step in 0..(world_size - 1) {
                let send_seg = (rank + world_size + 1 - step) % world_size;
                let recv_seg = (rank + world_size - step) % world_size;
                let (s_start, s_end) = segment_bounds(buf.len(), world_size, send_seg);
                let (r_start, r_end) = segment_bounds(buf.len(), world_size, recv_seg);
                let s_len = s_end - s_start;
                let r_len = r_end - r_start;
                let rounds = s_len.max(r_len).div_ceil(max_chunk_elems);

                for c in 0..rounds {
                    let s_lo = s_start + (c * max_chunk_elems).min(s_len);
                    let s_hi = s_start + ((c + 1) * max_chunk_elems).min(s_len);
                    let r_lo = r_start + (c * max_chunk_elems).min(r_len);
                    let r_hi = r_start + ((c + 1) * max_chunk_elems).min(r_len);
                    let cur_seq = *seq;
                    *seq = seq.wrapping_add(1).max(1);

                    bf16_slice_to_le_bytes(&buf[s_lo..s_hi], tx_scratch);
                    next.post_send_slot(slot, tx_scratch, cur_seq)?;
                    prev.wait_recv_slot(slot, (r_hi - r_lo) * 2, cur_seq, |rx_bytes| {
                        bf16_copy_from_le_bytes(&mut buf[r_lo..r_hi], rx_bytes);
                    })?;
                    next.wait_send_done()?;
                    slot ^= 1;
                }
            }

            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use std::{
        net::TcpListener,
        sync::mpsc::{self, Receiver, SyncSender},
        thread,
    };

    use siphon::{DecoderArchSpec, DecoderKvMode};

    use super::*;
    use crate::decoder_engine::{DecoderKvAddressing, StageRange};

    #[test]
    fn probe_rdma_devices_runs_safely_on_any_host() {
        let devices = probe_rdma_devices();
        for d in &devices {
            assert_ne!(d.name, "");
            assert!(d.port_num >= 1);
            let gid_str = d.format_gid();
            assert_eq!(gid_str.len(), 39);
            assert_ne!(d.link_layer_name(), "");
        }
    }

    #[test]
    fn rdma_qp_info_wire_round_trip() {
        let info = RdmaQpInfo {
            lid: 0x0042,
            qpn: 0x0012_3456,
            psn: 0x00AB_CDEF,
            gid: [
                0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xFF, 0xFF, 192, 168,
                100, 2,
            ],
            rkey: 0xDEAD_BEEF,
            vaddr: 0x0000_7F12_3456_0000,
            buf_len: 16 * 1024 * 1024,
        };
        let encoded = info.encode();
        assert_eq!(encoded.len(), RdmaQpInfo::WIRE_SIZE);
        let decoded = RdmaQpInfo::decode(&encoded).expect("RdmaQpInfo decode");
        assert_eq!(decoded, info);

        // PSN is masked to 24 bits on the wire.
        let mut high_psn = info;
        high_psn.psn = 0xFFAB_CDEF;
        let decoded_high = RdmaQpInfo::decode(&high_psn.encode()).expect("decode masked psn");
        assert_eq!(decoded_high.psn, 0x00AB_CDEF);

        // Truncated or oversized buffers fail cleanly.
        assert!(RdmaQpInfo::decode(&encoded[..41]).is_err());
        let mut oversized = encoded.to_vec();
        oversized.push(0);
        assert!(RdmaQpInfo::decode(&oversized).is_err());
    }

    #[test]
    fn rdma_transport_mode_parses_all_variants() {
        assert_eq!(
            "auto".parse::<RdmaTransport>().unwrap(),
            RdmaTransport::Auto
        );
        assert_eq!("TCP".parse::<RdmaTransport>().unwrap(), RdmaTransport::Tcp);
        assert_eq!(
            "Rdma".parse::<RdmaTransport>().unwrap(),
            RdmaTransport::Rdma
        );
        assert_eq!(RdmaTransport::Auto.as_str(), "auto");
        assert_eq!(RdmaTransport::Tcp.as_str(), "tcp");
        assert_eq!(RdmaTransport::Rdma.as_str(), "rdma");
        assert!("ib".parse::<RdmaTransport>().is_err());
    }

    struct MockRdmaLink {
        slot_cap: usize,
        tx: SyncSender<(usize, u32, Vec<u8>)>,
        rx: Receiver<(usize, u32, Vec<u8>)>,
    }

    impl RdmaChunkExchange for MockRdmaLink {
        fn slot_capacity_bytes(&self) -> usize {
            self.slot_cap
        }

        fn post_send_slot(&mut self, slot: usize, data: &[u8], seq: u32) -> Result<()> {
            ensure!(data.len() <= self.slot_cap, "mock TX exceeds slot cap");
            self.tx
                .send((slot, seq, data.to_vec()))
                .map_err(|_| anyhow!("mock RDMA peer channel closed"))
        }

        fn wait_send_done(&mut self) -> Result<()> {
            Ok(())
        }

        fn wait_recv_slot<R>(
            &mut self,
            slot: usize,
            expected_len: usize,
            seq: u32,
            f: impl FnOnce(&[u8]) -> R,
        ) -> Result<R> {
            let (rx_slot, rx_seq, bytes) = self
                .rx
                .recv()
                .map_err(|_| anyhow!("mock RDMA rx channel closed"))?;
            ensure!(rx_slot == slot, "mock slot mismatch {rx_slot} != {slot}");
            ensure!(rx_seq == seq, "mock seq mismatch {rx_seq} != {seq}");
            ensure!(
                bytes.len() == expected_len,
                "mock byte len {} != expected {expected_len}",
                bytes.len()
            );
            Ok(f(&bytes))
        }
    }

    fn make_mock_pair(slot_cap: usize) -> (MockRdmaLink, MockRdmaLink) {
        let (a_tx, b_rx) = mpsc::sync_channel(4);
        let (b_tx, a_rx) = mpsc::sync_channel(4);
        (
            MockRdmaLink {
                slot_cap,
                tx: a_tx,
                rx: a_rx,
            },
            MockRdmaLink {
                slot_cap,
                tx: b_tx,
                rx: b_rx,
            },
        )
    }

    #[test]
    fn rdma_all_reduce_two_node_swap_matches_fp32_reference() {
        let n_elems = 137usize;
        // Small slot capacity (32 bytes = 16 BF16 elements) forces multi-chunk 2-slot ping-pong!
        let (link0, link1) = make_mock_pair(32);

        let r0_init: Vec<u16> = (0..n_elems)
            .map(|i| f32_to_bf16(((i as f32) * 0.125) - 4.0))
            .collect();
        let r1_init: Vec<u16> = (0..n_elems)
            .map(|i| f32_to_bf16((((i * 3) as f32) * -0.0625) + 2.5))
            .collect();

        let ref_bf16: Vec<u16> = r0_init
            .iter()
            .zip(&r1_init)
            .map(|(&a, &b)| f32_to_bf16(bf16_to_f32(a) + bf16_to_f32(b)))
            .collect();

        let mut buf0 = r0_init;
        let mut buf1 = r1_init;

        let t0 = thread::spawn(move || {
            let mut topo = AllReduceTopology::TwoNode { peer: link0 };
            let mut seq = 1u32;
            let mut scratch = Vec::new();
            run_all_reduce_bf16_in_place(0, 2, &mut topo, &mut seq, &mut scratch, &mut buf0)
                .unwrap();
            buf0
        });
        let t1 = thread::spawn(move || {
            let mut topo = AllReduceTopology::TwoNode { peer: link1 };
            let mut seq = 1u32;
            let mut scratch = Vec::new();
            run_all_reduce_bf16_in_place(1, 2, &mut topo, &mut seq, &mut scratch, &mut buf1)
                .unwrap();
            buf1
        });

        let out0 = t0.join().unwrap();
        let out1 = t1.join().unwrap();
        assert_eq!(out0, ref_bf16);
        assert_eq!(out1, ref_bf16);
    }

    #[test]
    fn rdma_all_reduce_four_node_ring_matches_fp32_reference() {
        // Test both non-divisible (259) and tiny (3) vector lengths across 4 ranks with small
        // slot capacity forcing multi-chunk ping-pong inside every ring step.
        for &n_elems in &[259usize, 3usize, 16usize] {
            let world = 4usize;
            let mut prev_links: Vec<Option<MockRdmaLink>> = (0..world).map(|_| None).collect();
            let mut next_links: Vec<Option<MockRdmaLink>> = (0..world).map(|_| None).collect();
            for (r, next_slot) in next_links.iter_mut().enumerate() {
                let next_r = (r + 1) % world;
                // Directional edge r -> next_r (and unused reverse): give `r` `to_next`, `next_r` `from_prev`.
                let (a, b) = make_mock_pair(32);
                *next_slot = Some(a);
                prev_links[next_r] = Some(b);
            }

            let inits: Vec<Vec<u16>> = (0..world)
                .map(|r| {
                    (0..n_elems)
                        .map(|i| {
                            let v = ((i as f32) * 0.031_25 - 1.5) * (1.0 + 0.25 * (r as f32))
                                + if r % 2 == 0 { 0.5 } else { -0.25 };
                            f32_to_bf16(v)
                        })
                        .collect()
                })
                .collect();

            let fp32_ref: Vec<f32> = (0..n_elems)
                .map(|i| inits.iter().map(|row| bf16_to_f32(row[i])).sum::<f32>())
                .collect();

            let mut handles = Vec::with_capacity(world);
            for r in 0..world {
                let prev = prev_links[r].take().unwrap();
                let next = next_links[r].take().unwrap();
                let mut buf = inits[r].clone();
                handles.push(thread::spawn(move || {
                    let mut topo = AllReduceTopology::Ring { prev, next };
                    let mut seq = 1u32;
                    let mut scratch = Vec::new();
                    run_all_reduce_bf16_in_place(
                        r,
                        world,
                        &mut topo,
                        &mut seq,
                        &mut scratch,
                        &mut buf,
                    )
                    .unwrap();
                    buf
                }));
            }

            let outputs: Vec<Vec<u16>> = handles.into_iter().map(|h| h.join().unwrap()).collect();
            // All 4 ranks must agree bit-for-bit after all-gather.
            for r in 1..world {
                assert_eq!(outputs[r], outputs[0], "rank {r} diverged from rank 0");
            }
            // Every element must match FP32 reference within BF16 rounding tolerance (3 sequential adds).
            for (i, (&got_bits, &exp)) in outputs[0].iter().zip(&fp32_ref).enumerate() {
                let got = bf16_to_f32(got_bits);
                let tol = exp.abs() * 0.02 + 0.03;
                assert!(
                    (got - exp).abs() <= tol,
                    "n_elems={n_elems} elem[{i}]: got {got}, expected {exp} (tol={tol})"
                );
            }
        }
    }

    struct DummyStageBackend {
        spec: DecoderArchSpec,
        stage: StageRange,
        last_hidden: Vec<u8>,
    }

    impl DummyStageBackend {
        fn new() -> Self {
            let mut spec = DecoderArchSpec::from_hf_config_str(
                r#"{
                    "model_type": "llama",
                    "hidden_size": 8,
                    "intermediate_size": 16,
                    "num_hidden_layers": 1,
                    "num_attention_heads": 2,
                    "num_key_value_heads": 2,
                    "vocab_size": 16
                }"#,
            )
            .expect("dummy llama spec");
            spec.arch_name = "dummy_rdma_test".to_owned();
            Self {
                spec,
                stage: StageRange::full(1),
                last_hidden: Vec::new(),
            }
        }
    }

    impl DecoderBackend for DummyStageBackend {
        type VisionSpan = ();

        fn backend_name(&self) -> &'static str {
            "dummy_rdma"
        }

        fn device_name(&self) -> String {
            "DummyCPU".to_owned()
        }

        fn arch_spec(&self) -> &DecoderArchSpec {
            &self.spec
        }

        fn total_weight_bytes(&self) -> usize {
            1024
        }

        fn max_batch_limit(&self) -> usize {
            4
        }

        fn kv_mode(&self) -> DecoderKvMode {
            DecoderKvMode::Bf16
        }

        fn stage_range(&self) -> StageRange {
            self.stage
        }

        fn forward_chunk(
            &mut self,
            tokens: &[u32],
            _kv_mode: DecoderKvAddressing<'_>,
            _compute_logits: bool,
            _all_rows_logits: bool,
            _run_argmax: bool,
        ) -> Result<()> {
            self.last_hidden = vec![0u8; tokens.len() * self.spec.hidden * 2];
            Ok(())
        }

        fn read_logits(&self, rows: usize) -> Result<Vec<f32>> {
            Ok(vec![1.0_f32; rows * self.spec.vocab])
        }

        fn read_argmax(&self, rows: usize) -> Result<Vec<u32>> {
            Ok(vec![7u32; rows])
        }
    }

    #[test]
    fn rdma_transport_auto_falls_back_cleanly_to_tcp_worker() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind localhost");
        let addr = listener.local_addr().unwrap();
        let worker = thread::spawn(move || {
            serve_rdma_stage_worker(listener, DummyStageBackend::new(), RdmaTransport::Tcp)
        });

        let mut transport = RdmaTransport::Auto
            .connect_stage(addr)
            .expect("auto transport should fall back cleanly to TCP");
        assert_eq!(transport.handshake().arch_name, "dummy_rdma_test");

        let kv = OwnedKvAddressing::SingleSlot {
            slot: 0,
            pos0: 0,
            global_base: 0,
            global_limit: 128,
        };
        let out = transport
            .forward_chunk(
                StageForwardInput::Tokens(vec![1, 2]),
                2,
                &kv,
                true,
                false,
                true,
                ActivationWireFormat::Bf16,
            )
            .expect("forward_chunk over auto-fallback TCP");
        match out {
            StageForwardOutput::ArgmaxU32(ids) => assert_eq!(ids, vec![7]),
            other => panic!("unexpected output {other:?}"),
        }

        transport.shutdown().expect("clean shutdown");
        worker.join().unwrap().expect("worker exited cleanly");
    }
}
