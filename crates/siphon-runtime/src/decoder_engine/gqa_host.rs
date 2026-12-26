//! Host-fallback GQA QK-norm / RoPE / KV append (and optional host attention) extracted from
//! `unified_layers` to keep attention dispatch modular.

use anyhow::Result;
use siphon::PosEncSpec;

use super::{
    common::{AttnGeom, run_host_kv_and_attn_slices},
    driver::{BufSlice, DeviceDriver, KernelArgs, KernelId},
    layer_plan::{KvSlotSlice, KvSlotSlices, host_kv_rows},
    unified::DecoderState,
};
use crate::linear_weights::DeviceBuffer;

impl<B: DeviceBuffer> DecoderState<B> {
    #[expect(
        clippy::too_many_lines,
        clippy::similar_names,
        reason = "host fallback for scaled/partial RoPE, L2Clip, or unaligned KV layers with optional GPU attention"
    )]
    pub(super) fn run_gqa_host_fallback<D: DeviceDriver<Buf = B>>(
        &mut self,
        driver: &mut D,
        local_l: usize,
        g: AttnGeom,
        pos_enc: &PosEncSpec,
        kv_slices: &KvSlotSlices,
        use_gpu_attn: bool,
    ) -> Result<()> {
        let q_w = g.n_q * g.head_dim;
        let kv_w = g.n_kv * g.head_dim;
        let rows_per_slice = kv_slices.rows_per_slice;
        let can_gpu_attn = use_gpu_attn
            && driver.has_kernel(KernelId::GqaAttnBf16)
            && driver.caps().is_storage_offset_aligned(q_w * 2);

        for &slice in kv_slices.as_slice() {
            let KvSlotSlice {
                slot,
                pos0,
                global_base,
                global_limit,
                row_idx,
            } = slice;
            let q_off = row_idx * q_w * 2;
            let kv_off = row_idx * kv_w * 2;
            let q_bytes_len = rows_per_slice * q_w * 2;
            let kv_bytes_len = rows_per_slice * kv_w * 2;

            let global_kv_cap = global_limit.min(self.capacity.saturating_sub(global_base));
            let (kv_k, kv_v, kv_base_bytes, kv_cap, is_ring) = self.kv.resolve_bf16_gqa(
                local_l,
                slot,
                global_base,
                global_kv_cap,
                self.swa_ring_cap,
                kv_w,
            );
            let row_bytes = kv_w * 2;
            let end = pos0 + rows_per_slice;
            let rows = host_kv_rows(pos0..end, g.window, !can_gpu_attn, kv_cap, is_ring);
            let host_rows = if is_ring { kv_cap } else { end };
            let mut h_q = vec![0u8; q_bytes_len];
            let mut h_k = vec![0u8; kv_bytes_len];
            let mut h_v = vec![0u8; kv_bytes_len];
            // Zeroed pages that no row touches are never committed.
            let mut h_kv_k = vec![0u8; host_rows * row_bytes];
            let mut h_kv_v = vec![0u8; host_rows * row_bytes];
            driver.copy_dtoh(&self.q_buf, q_off, &mut h_q)?;
            driver.copy_dtoh(&self.k_buf, kv_off, &mut h_k)?;
            driver.copy_dtoh(&self.v_buf, kv_off, &mut h_v)?;
            for span in rows.read {
                if span.is_empty() {
                    continue;
                }
                let bytes = span.start * row_bytes..span.end * row_bytes;
                let src = kv_base_bytes + bytes.start;
                driver.copy_dtoh(kv_k, src, &mut h_kv_k[bytes.clone()])?;
                driver.copy_dtoh(kv_v, src, &mut h_kv_v[bytes])?;
            }

            let h_gate = if !can_gpu_attn && g.output_gate {
                let mut gb = vec![0u8; q_bytes_len];
                driver.copy_dtoh(&self.gate_buf, q_off, &mut gb)?;
                Some(gb)
            } else {
                None
            };
            let mut h_out = (!can_gpu_attn).then(|| vec![0u8; q_bytes_len]);
            run_host_kv_and_attn_slices(
                &mut h_q,
                &mut h_k,
                &h_v,
                &mut h_kv_k,
                &mut h_kv_v,
                h_gate.as_deref(),
                h_out.as_deref_mut(),
                pos0,
                rows_per_slice,
                g,
                pos_enc,
                self.host_qk_norms[local_l].q.as_deref(),
                self.host_qk_norms[local_l].k.as_deref(),
                kv_cap,
                is_ring,
            );

            driver.copy_htod(&h_q, &mut self.q_buf, q_off)?;
            let (kv_k_m, kv_v_m, kv_base_bytes, _, _) = self.kv.resolve_bf16_gqa_mut(
                local_l,
                slot,
                global_base,
                global_kv_cap,
                self.swa_ring_cap,
                kv_w,
            );
            for span in rows.write {
                if span.is_empty() {
                    continue;
                }
                let bytes = span.start * row_bytes..span.end * row_bytes;
                let dst = kv_base_bytes + bytes.start;
                driver.copy_htod(&h_kv_k[bytes.clone()], kv_k_m, dst)?;
                driver.copy_htod(&h_kv_v[bytes], kv_v_m, dst)?;
            }

            if let Some(out) = h_out {
                driver.copy_htod(&out, &mut self.attn_out, q_off)?;
            } else {
                let (kv_k, kv_v, kv_base_bytes, kv_cap, is_ring) = self.kv.resolve_bf16_gqa(
                    local_l,
                    slot,
                    global_base,
                    global_kv_cap,
                    self.swa_ring_cap,
                    kv_w,
                );
                let kv_span_bytes = kv_cap * row_bytes;
                let (grid, block) = driver.attn_launch_geometry(
                    KernelId::GqaAttnBf16,
                    g.n_q,
                    g.n_kv,
                    rows_per_slice,
                    1,
                );
                let mut aa = KernelArgs::new();
                aa.slice(BufSlice::range(&self.q_buf, q_off, q_bytes_len))
                    .slice(BufSlice::range(kv_k, kv_base_bytes, kv_span_bytes))
                    .slice(BufSlice::range(kv_v, kv_base_bytes, kv_span_bytes))
                    .slice(BufSlice::range(&self.gate_buf, q_off, q_bytes_len))
                    .slice(BufSlice::range(&self.attn_out, q_off, q_bytes_len))
                    .u32(pos0 as u32)
                    .u32(rows_per_slice as u32)
                    .u32(g.n_q as u32)
                    .u32(g.n_kv as u32)
                    .u32(g.head_dim as u32)
                    .f32(g.scale)
                    .u32(if is_ring { g.window as u32 } else { 0 })
                    .u32(kv_cap as u32)
                    .u32(u32::from(is_ring))
                    .u32(u32::from(g.output_gate));
                driver.launch_kernel(KernelId::GqaAttnBf16, grid, block, 0, &aa)?;
            }
        }
        Ok(())
    }
}
