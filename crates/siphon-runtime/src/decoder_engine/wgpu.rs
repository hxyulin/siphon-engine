//! Live portable `wgpu` (WebGPU / WGSL 1.0) [`DecoderBackend`] for [`GenericDecoderEngine`].
//!
//! Runs dense GQA/MHA [`DecoderArchSpec`] checkpoints (`Llama 3`, `Qwen 2/3`, `Gemma 2/3` with
//! SWA + softcap, `Mistral`) natively across Apple Metal, Vulkan, DirectX 12, and browser WebGPU
//! via Laminar's portable WGSL 1.0 BF16-weight shader suite
//! (`laminar_core::dsl::lower_wgsl::emit_webgpu_bf16_decoder_shaders()`) and
//! [`laminar_runtime::wgpu_rt::WgpuRuntime`]. Zero handwritten shaders live in Siphon.

use std::path::Path;

use anyhow::{Context as _, Result, bail, ensure};
use laminar_runtime::wgpu_rt::{WgpuPipeline, WgpuRuntime, wgpu};
use siphon::{
    DecoderArchSpec, DecoderKvMode, FfnSpec, MixerSpec, NormKind, PosEncSpec, QkNormSpec,
    SWA_RING_EXTRA,
};
use siphon_kernels::emit_webgpu_bf16_decoder_shaders;

use crate::{
    decoder_engine::{
        DEFAULT_DECODER_PREFILL_CHUNK, DecoderBackend, DecoderKvAddressing, DecoderLoadOptions,
        GenericDecoderEngine, MAX_DECODER_LOGIT_ROWS, StageRange, norm_plus_one_flag,
    },
    kv_pool::SwaPrefixSnapshot,
    linear_weights::{GenericFfnWeights, GenericLayerWeights, GenericMixerWeights, LinearWeight},
    weight_loader::{DeviceAllocator, load_weight_matrix},
};

use super::common::{
    AttnGeom, DecoderDimSummary, LoadedDecoderWeights, decoder_weight_bytes,
    load_and_validate_dense_gqa_spec, load_decoder_core_weights, open_decoder_checkpoint,
    resolve_prefill_chunk, resolve_stage,
};

/// Maximum concurrent request slots supported by [`WgpuDecoderBackend`].
pub const MAX_GENERIC_WGPU_BATCH: usize = 8;

/// Maximum `head_dim` supported by Laminar's portable WGSL 1.0 `gqa_attn_f32` (`smem[256]`).
const MAX_WGPU_HEAD_DIM: usize = 256;

/// [`DeviceAllocator`] backed by [`WgpuRuntime`], padding allocations to 4-byte multiples so
/// WGSL `array<u32>` storage bindings are always validly aligned.
struct WgpuAllocator<'a>(&'a WgpuRuntime);

impl DeviceAllocator for WgpuAllocator<'_> {
    type Buf = wgpu::Buffer;

    fn upload_bytes(&self, bytes: &[u8]) -> Result<Self::Buf> {
        if bytes.is_empty() {
            return Ok(self.0.create_storage_empty("siphon_wgpu_empty", 4));
        }
        if bytes.len().is_multiple_of(4) {
            Ok(self.0.create_storage_init("siphon_wgpu_weight", bytes))
        } else {
            let mut padded = bytes.to_vec();
            padded.resize(bytes.len().div_ceil(4) * 4, 0);
            Ok(self.0.create_storage_init("siphon_wgpu_weight", &padded))
        }
    }

    fn alloc_zeros(&self, bytes: usize) -> Result<Self::Buf> {
        let aligned = bytes.div_ceil(4).max(1) * 4;
        Ok(self
            .0
            .create_storage_empty("siphon_wgpu_zero", aligned as u64))
    }
}

struct WgpuPipelines {
    embed: WgpuPipeline,
    rmsnorm: WgpuPipeline,
    gemm: WgpuPipeline,
    act_mul: WgpuPipeline,
    add_inplace: WgpuPipeline,
    rope_qknorm_kv: WgpuPipeline,
    gqa_attn: WgpuPipeline,
    argmax_rows: WgpuPipeline,
}

impl WgpuPipelines {
    fn compile(rt: &WgpuRuntime) -> Self {
        let sh = emit_webgpu_bf16_decoder_shaders();
        Self {
            embed: rt.compile_wgsl("bf16_embed_lookup", sh.bf16_embed_lookup, "main"),
            rmsnorm: rt.compile_wgsl("rmsnorm_bf16_w", sh.rmsnorm_bf16_w, "main"),
            gemm: rt.compile_wgsl("gemm_bf16_f32", sh.gemm_bf16_f32, "main"),
            act_mul: rt.compile_wgsl("act_mul_f32", sh.act_mul_f32, "main"),
            add_inplace: rt.compile_wgsl("add_inplace_f32", sh.add_inplace_f32, "main"),
            rope_qknorm_kv: rt.compile_wgsl("rope_qknorm_kv_f32", sh.rope_qknorm_kv_f32, "main"),
            gqa_attn: rt.compile_wgsl("gqa_attn_f32", sh.gqa_attn_f32, "main"),
            argmax_rows: rt.compile_wgsl("argmax_rows_f32", sh.argmax_rows_f32, "main"),
        }
    }
}

struct WgpuLayerKv {
    k_cache: wgpu::Buffer,
    v_cache: wgpu::Buffer,
    window: usize,
    ring_cap: usize,
    slot_f32_elems: usize,
}

/// Portable `wgpu` (WebGPU / WGSL 1.0) backend for [`GenericDecoderEngine`].
pub struct WgpuDecoderBackend {
    rt: WgpuRuntime,
    pipes: WgpuPipelines,
    spec: DecoderArchSpec,
    stage: StageRange,
    embed_bf16: Option<wgpu::Buffer>,
    layers: Vec<GenericLayerWeights<wgpu::Buffer>>,
    /// Per-layer concatenated `[q_norm_bf16, k_norm_bf16]` buffer (or 16B dummy when unused).
    qk_norm_pairs: Vec<wgpu::Buffer>,
    kv_caches: Vec<WgpuLayerKv>,
    final_norm: Option<wgpu::Buffer>,
    lm_head: Option<LinearWeight<wgpu::Buffer>>,
    total_weight_bytes: usize,
    capacity: usize,
    max_batch: usize,
    max_chunk: usize,
    swa_slot_bytes: usize,
    num_swa_layers: usize,
    // Pre-allocated FP32 activation & staging scratch buffers.
    tok_ids_buf: wgpu::Buffer,
    row_meta_buf: wgpu::Buffer,
    residual: wgpu::Buffer,
    normed: wgpu::Buffer,
    q_buf: wgpu::Buffer,
    k_buf: wgpu::Buffer,
    v_buf: wgpu::Buffer,
    gate_buf: wgpu::Buffer,
    attn_out: wgpu::Buffer,
    sub_out: wgpu::Buffer,
    mlp_gate: wgpu::Buffer,
    mlp_up: wgpu::Buffer,
    mlp_act: wgpu::Buffer,
    lm_in: wgpu::Buffer,
    logits_buf: wgpu::Buffer,
    argmax_buf: wgpu::Buffer,
}

/// Complete portable `wgpu` runtime for any BF16 dense [`DecoderArchSpec`] checkpoint.
pub type GenericWgpuDecoderModel = GenericDecoderEngine<WgpuDecoderBackend>;

impl GenericWgpuDecoderModel {
    /// Auto-detects `config.json`, loads BF16 weights onto `wgpu`, allocates KV caches, and
    /// constructs a ready-to-run [`GenericWgpuDecoderModel`].
    pub fn load(model_dir: impl AsRef<Path>, capacity: usize, max_batch: usize) -> Result<Self> {
        Self::load_with_options(model_dir, DecoderLoadOptions::bf16(capacity, max_batch))
    }

    /// Auto-detects `config.json` and loads a `wgpu` decoder according to `opts`.
    pub fn load_with_options(
        model_dir: impl AsRef<Path>,
        opts: DecoderLoadOptions<'_>,
    ) -> Result<Self> {
        let max_batch = opts.max_batch.clamp(1, MAX_GENERIC_WGPU_BATCH);
        let backend = WgpuDecoderBackend::load_with_options(model_dir.as_ref(), opts)?;
        let cap = backend.capacity;
        let max_chunk = backend.max_chunk;
        Self::from_backend(backend, cap, max_batch, max_chunk)
    }

    /// Loads a checkpoint on `wgpu` using an explicit [`DecoderArchSpec`] override.
    pub fn load_with_spec(
        model_dir: impl AsRef<Path>,
        spec: &DecoderArchSpec,
        capacity: usize,
        max_batch: usize,
    ) -> Result<Self> {
        let max_batch = max_batch.clamp(1, MAX_GENERIC_WGPU_BATCH);
        let backend = WgpuDecoderBackend::load_with_spec_and_options(
            model_dir.as_ref(),
            spec,
            DecoderLoadOptions::bf16(capacity, max_batch),
        )?;
        let cap = backend.capacity;
        let max_chunk = backend.max_chunk;
        Self::from_backend(backend, cap, max_batch, max_chunk)
    }
}

fn bf16_linear_buf<'a>(
    w: &'a LinearWeight<wgpu::Buffer>,
    label: &str,
) -> Result<(&'a wgpu::Buffer, usize, usize)> {
    match w {
        LinearWeight::Bf16 { w, out_dim, in_dim } => Ok((w, *out_dim, *in_dim)),
        other => bail!(
            "WgpuDecoderBackend currently requires BF16 weights for `{label}`, got {:?}",
            other.format()
        ),
    }
}

fn u32_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn encode_pass_dispatch(
    device: &wgpu::Device,
    enc: &mut wgpu::CommandEncoder,
    pipe: &WgpuPipeline,
    buffers: &[&wgpu::Buffer],
    workgroups: [u32; 3],
) {
    let entries: Vec<wgpu::BindGroupEntry<'_>> = buffers
        .iter()
        .enumerate()
        .map(|(i, buf)| wgpu::BindGroupEntry {
            binding: i as u32,
            resource: buf.as_entire_binding(),
        })
        .collect();
    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(&pipe.label),
        layout: &pipe.bind_group_layout,
        entries: &entries,
    });
    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some(&pipe.label),
        timestamp_writes: None,
    });
    pass.set_pipeline(&pipe.pipeline);
    pass.set_bind_group(0, &bg, &[]);
    pass.dispatch_workgroups(workgroups[0], workgroups[1], workgroups[2]);
}

impl WgpuDecoderBackend {
    /// Loads a dense BF16 Hugging Face checkpoint onto `wgpu` driven by `config.json`.
    pub fn load(model_dir: &Path, capacity: usize, max_batch: usize) -> Result<Self> {
        Self::load_with_options(model_dir, DecoderLoadOptions::bf16(capacity, max_batch))
    }

    /// Loads a dense BF16 Hugging Face checkpoint onto `wgpu` according to `opts`.
    pub fn load_with_options(model_dir: &Path, opts: DecoderLoadOptions<'_>) -> Result<Self> {
        let spec = load_and_validate_dense_gqa_spec(model_dir)?;
        Self::load_with_spec_and_options(model_dir, &spec, opts)
    }

    /// Loads a dense BF16 checkpoint onto `wgpu` using an explicit [`DecoderArchSpec`].
    #[expect(
        clippy::too_many_lines,
        reason = "backend weight loading, QK-norm packing, KV cache and scratch allocation"
    )]
    pub fn load_with_spec_and_options(
        model_dir: &Path,
        spec: &DecoderArchSpec,
        opts: DecoderLoadOptions<'_>,
    ) -> Result<Self> {
        spec.validate()?;
        let stage = resolve_stage(spec, opts.stage)?;
        ensure!(
            spec.hidden.is_multiple_of(2),
            "WgpuDecoderBackend requires even hidden_size (got {})",
            spec.hidden
        );

        let rt = WgpuRuntime::new_blocking().context("initializing Laminar WgpuRuntime")?;
        let pipes = WgpuPipelines::compile(&rt);
        let alloc = WgpuAllocator(&rt);

        let (index, scheme) = open_decoder_checkpoint(model_dir, spec)?;
        let dims = DecoderDimSummary::from_spec_range(spec, stage, DecoderKvMode::Bf16);
        ensure!(
            !dims.has_mamba2 && !dims.has_moe,
            "WgpuDecoderBackend supports dense GQA/MHA models (Mamba-2 / MoE not yet enabled on wgpu)"
        );
        ensure!(
            dims.max_hd <= MAX_WGPU_HEAD_DIM,
            "WgpuDecoderBackend supports head_dim <= {MAX_WGPU_HEAD_DIM}, got {}",
            dims.max_hd
        );

        let max_batch = opts.max_batch.clamp(1, MAX_GENERIC_WGPU_BATCH);
        let capacity = opts.capacity.max(dims.max_window.max(64));
        let max_chunk = resolve_prefill_chunk(DEFAULT_DECODER_PREFILL_CHUNK, capacity, false);

        let embed_bf16 = if stage.has_embed {
            let emb = load_weight_matrix(
                &index,
                &alloc,
                &scheme.embed_name(),
                spec.vocab,
                spec.hidden,
            )?;
            match emb {
                LinearWeight::Bf16 { w, .. } => Some(w),
                other => bail!(
                    "WgpuDecoderBackend requires BF16 embed_tokens, got {:?}",
                    other.format()
                ),
            }
        } else {
            None
        };

        let LoadedDecoderWeights {
            layers,
            final_norm,
            lm_head,
        } = load_decoder_core_weights(&index, &alloc, spec, &scheme, stage)?;

        // Concatenate per-layer [q_norm, k_norm] BF16 buffers for `rope_qknorm_kv_f32`.
        let mut qk_norm_pairs = Vec::with_capacity(layers.len());
        let mut copy_enc = rt
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("siphon_wgpu_qk_pack"),
            });
        for (idx, lw) in layers.iter().enumerate() {
            let lspec = &spec.layers[stage.start_layer + idx];
            if let (MixerSpec::GqaAttn { head_dim, .. }, GenericMixerWeights::GqaAttn(aw)) =
                (&lspec.mixer, &lw.mixer)
            {
                if let (Some(qn), Some(kn)) = (&aw.q_norm, &aw.k_norm) {
                    let bytes_per = (*head_dim * 2) as u64;
                    let pair = rt.create_storage_empty("qk_norm_pair", (bytes_per * 2).max(16));
                    copy_enc.copy_buffer_to_buffer(qn, 0, &pair, 0, bytes_per);
                    copy_enc.copy_buffer_to_buffer(kn, 0, &pair, bytes_per, bytes_per);
                    qk_norm_pairs.push(pair);
                } else {
                    qk_norm_pairs.push(rt.create_storage_empty("qk_norm_dummy", 16));
                }
            } else {
                qk_norm_pairs.push(rt.create_storage_empty("qk_norm_dummy", 16));
            }
        }
        rt.queue.submit(Some(copy_enc.finish()));

        // Allocate FP32 KV caches (global: [capacity, n_kv * hd], SWA: [max_batch * ring_cap, n_kv * hd]).
        let mut kv_caches = Vec::with_capacity(layers.len());
        let mut num_swa_layers = 0usize;
        let mut swa_slot_bytes = 0usize;
        for idx in 0..layers.len() {
            let lspec = &spec.layers[stage.start_layer + idx];
            let MixerSpec::GqaAttn {
                n_kv,
                head_dim,
                window,
                ..
            } = lspec.mixer
            else {
                bail!("WgpuDecoderBackend requires GqaAttn layers");
            };
            let kv_w = n_kv * head_dim;
            let (win, ring_cap, total_slots, slot_elems) = if let Some(w) = window {
                let rc = w + SWA_RING_EXTRA;
                num_swa_layers += 1;
                let se = rc * kv_w;
                swa_slot_bytes = swa_slot_bytes.max(se * 4);
                (w, rc, max_batch * rc, se)
            } else {
                (0, 0, capacity, capacity * kv_w)
            };
            let byte_len = (total_slots * kv_w * 4).max(16) as u64;
            kv_caches.push(WgpuLayerKv {
                k_cache: rt.create_storage_empty("wgpu_k_cache", byte_len),
                v_cache: rt.create_storage_empty("wgpu_v_cache", byte_len),
                window: win,
                ring_cap,
                slot_f32_elems: slot_elems,
            });
        }

        let embed_bytes = embed_bf16.as_ref().map_or(0, |b| b.size() as usize);
        let total_weight_bytes =
            decoder_weight_bytes(embed_bytes, &layers, final_norm.as_ref(), lm_head.as_ref());

        let h = spec.hidden;
        let logit_rows = MAX_DECODER_LOGIT_ROWS.min(max_chunk);
        let mk_f32 =
            |label: &str, elems: usize| rt.create_storage_empty(label, (elems.max(4) * 4) as u64);

        Ok(Self {
            pipes,
            spec: spec.clone(),
            stage,
            embed_bf16,
            layers,
            qk_norm_pairs,
            kv_caches,
            final_norm,
            lm_head,
            total_weight_bytes,
            capacity,
            max_batch,
            max_chunk,
            swa_slot_bytes,
            num_swa_layers,
            tok_ids_buf: mk_f32("wgpu_tok_ids", max_chunk),
            row_meta_buf: mk_f32("wgpu_row_meta", max_chunk * 4),
            residual: mk_f32("wgpu_residual", max_chunk * h),
            normed: mk_f32("wgpu_normed", max_chunk * h),
            q_buf: mk_f32("wgpu_q", max_chunk * dims.max_q_w),
            k_buf: mk_f32("wgpu_k", max_chunk * dims.max_kv_w),
            v_buf: mk_f32("wgpu_v", max_chunk * dims.max_kv_w),
            gate_buf: mk_f32("wgpu_gate", max_chunk * dims.max_q_w),
            attn_out: mk_f32("wgpu_attn_out", max_chunk * dims.max_q_w),
            sub_out: mk_f32("wgpu_sub_out", max_chunk * h),
            mlp_gate: mk_f32("wgpu_mlp_gate", max_chunk * dims.max_inter),
            mlp_up: mk_f32("wgpu_mlp_up", max_chunk * dims.max_inter),
            mlp_act: mk_f32("wgpu_mlp_act", max_chunk * dims.max_inter),
            lm_in: mk_f32("wgpu_lm_in", logit_rows * h),
            logits_buf: mk_f32("wgpu_logits", logit_rows * spec.vocab),
            argmax_buf: mk_f32("wgpu_argmax", logit_rows),
            rt,
        })
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors WGSL_RMSNORM_BF16_W uniform ABI parameters"
    )]
    fn dispatch_rmsnorm(
        &self,
        enc: &mut wgpu::CommandEncoder,
        src: &wgpu::Buffer,
        w_bf16: &wgpu::Buffer,
        dst: &wgpu::Buffer,
        rows: usize,
        dim: usize,
        eps: f32,
        plus_one: u32,
    ) {
        let uniform = self.rt.create_uniform_init(
            "rms_u",
            &u32_bytes(&[rows as u32, dim as u32, plus_one, eps.to_bits()]),
        );
        encode_pass_dispatch(
            &self.rt.device,
            enc,
            &self.pipes.rmsnorm,
            &[src, w_bf16, dst, &uniform],
            [rows as u32, 1, 1],
        );
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors WGSL_GEMM_BF16_F32 uniform ABI parameters"
    )]
    fn dispatch_gemm(
        &self,
        enc: &mut wgpu::CommandEncoder,
        w_bf16: &wgpu::Buffer,
        inp: &wgpu::Buffer,
        out: &wgpu::Buffer,
        m_rows: usize,
        n_cols: usize,
        k_dim: usize,
        residual_add: bool,
        out_scale: f32,
        softcap: f32,
    ) {
        let flags = u32::from(residual_add);
        let uniform = self.rt.create_uniform_init(
            "gemm_u",
            &u32_bytes(&[
                m_rows as u32,
                n_cols as u32,
                k_dim as u32,
                flags,
                out_scale.to_bits(),
                softcap.to_bits(),
                0,
                0,
            ]),
        );
        encode_pass_dispatch(
            &self.rt.device,
            enc,
            &self.pipes.gemm,
            &[w_bf16, inp, out, &uniform],
            [(n_cols as u32).div_ceil(4), m_rows as u32, 1],
        );
    }

    fn dispatch_act_mul(
        &self,
        enc: &mut wgpu::CommandEncoder,
        gate: &wgpu::Buffer,
        up: &wgpu::Buffer,
        out: &wgpu::Buffer,
        n_elems: usize,
        mode: u32,
    ) {
        let u = self
            .rt
            .create_uniform_init("act_u", &u32_bytes(&[n_elems as u32, mode, 0, 0]));
        encode_pass_dispatch(
            &self.rt.device,
            enc,
            &self.pipes.act_mul,
            &[gate, up, out, &u],
            [(n_elems as u32).div_ceil(128), 1, 1],
        );
    }

    fn dispatch_add_inplace(
        &self,
        enc: &mut wgpu::CommandEncoder,
        x: &wgpu::Buffer,
        y: &wgpu::Buffer,
        n_elems: usize,
        alpha: f32,
    ) {
        let u = self.rt.create_uniform_init(
            "add_u",
            &u32_bytes(&[n_elems as u32, 0, 0, alpha.to_bits()]),
        );
        encode_pass_dispatch(
            &self.rt.device,
            enc,
            &self.pipes.add_inplace,
            &[x, y, &u],
            [(n_elems as u32).div_ceil(128), 1, 1],
        );
    }
}

impl DecoderBackend for WgpuDecoderBackend {
    type VisionSpan = ();

    fn backend_name(&self) -> &'static str {
        "Wgpu"
    }

    fn device_name(&self) -> String {
        self.rt.adapter_name.clone()
    }

    fn arch_spec(&self) -> &DecoderArchSpec {
        &self.spec
    }

    fn total_weight_bytes(&self) -> usize {
        self.total_weight_bytes
    }

    fn max_batch_limit(&self) -> usize {
        self.max_batch
    }

    fn stage_range(&self) -> StageRange {
        self.stage
    }

    #[expect(
        clippy::too_many_lines,
        reason = "full dense GQA decoder forward pass across all layers and LM head"
    )]
    fn forward_chunk(
        &mut self,
        tokens: &[u32],
        kv_mode: DecoderKvAddressing<'_>,
        compute_logits: bool,
        all_rows_logits: bool,
        run_argmax: bool,
    ) -> Result<()> {
        let n_toks = tokens.len();
        ensure!(
            n_toks > 0 && n_toks <= self.max_chunk,
            "invalid chunk size {n_toks}"
        );
        let h = self.spec.hidden;

        // 1. Upload input token IDs & run BF16 embedding lookup
        let embed_buf = self
            .embed_bf16
            .as_ref()
            .context("WgpuDecoderBackend missing embed_bf16")?;
        self.rt
            .queue
            .write_buffer(&self.tok_ids_buf, 0, &u32_bytes(tokens));

        let mut enc = self
            .rt
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("siphon_wgpu_forward"),
            });

        let embed_scale = self.spec.embed.scale.unwrap_or(1.0_f32);
        let emb_u = self.rt.create_uniform_init(
            "emb_u",
            &u32_bytes(&[n_toks as u32, h as u32, 0, embed_scale.to_bits()]),
        );
        encode_pass_dispatch(
            &self.rt.device,
            &mut enc,
            &self.pipes.embed,
            &[embed_buf, &self.tok_ids_buf, &self.residual, &emb_u],
            [((n_toks * h) as u32).div_ceil(128), 1, 1],
        );

        // Precompute per-layer row_meta buffers for global & SWA KV addressing
        let build_row_meta = |kv: &WgpuLayerKv| -> Result<(wgpu::Buffer, wgpu::Buffer)> {
            let mut rope_meta = Vec::with_capacity(n_toks * 4);
            let mut attn_meta = Vec::with_capacity(n_toks * 4);
            match kv_mode {
                DecoderKvAddressing::SingleSlot {
                    slot,
                    pos0,
                    global_base,
                    global_limit,
                } => {
                    for r in 0..n_toks {
                        let pos = pos0 + r;
                        let (kv_dst, kv_base) = if kv.window > 0 {
                            let base = slot * kv.ring_cap;
                            (base + (pos % kv.ring_cap), base)
                        } else {
                            ensure!(
                                pos < global_limit,
                                "KV pos {pos} exceeds slot global_limit {global_limit}"
                            );
                            (global_base + pos, global_base)
                        };
                        rope_meta.extend_from_slice(&[pos as u32, kv_dst as u32, 0, 0]);
                        attn_meta.extend_from_slice(&[
                            pos as u32,
                            kv_base as u32,
                            kv.window as u32,
                            kv.ring_cap as u32,
                        ]);
                    }
                }
                DecoderKvAddressing::BatchedSlots {
                    slots,
                    positions,
                    global_bases,
                    global_limits,
                } => {
                    ensure!(slots.len() == n_toks, "batched slots len != n_toks");
                    for r in 0..n_toks {
                        let pos = positions[r];
                        let (kv_dst, kv_base) = if kv.window > 0 {
                            let base = slots[r] * kv.ring_cap;
                            (base + (pos % kv.ring_cap), base)
                        } else {
                            ensure!(
                                pos < global_limits[r],
                                "KV pos {pos} exceeds global_limit {}",
                                global_limits[r]
                            );
                            (global_bases[r] + pos, global_bases[r])
                        };
                        rope_meta.extend_from_slice(&[pos as u32, kv_dst as u32, 0, 0]);
                        attn_meta.extend_from_slice(&[
                            pos as u32,
                            kv_base as u32,
                            kv.window as u32,
                            kv.ring_cap as u32,
                        ]);
                    }
                }
            }
            Ok((
                self.rt
                    .create_storage_init("rope_meta", &u32_bytes(&rope_meta)),
                self.rt
                    .create_storage_init("attn_meta", &u32_bytes(&attn_meta)),
            ))
        };

        // 2. Transformer layers
        for idx in 0..self.layers.len() {
            let lspec = &self.spec.layers[self.stage.start_layer + idx];
            let lw = &self.layers[idx];
            let kv = &self.kv_caches[idx];

            // 2a. Pre-mixer RMSNorm -> `normed`
            if let (Some(norm_spec), Some(norm_w)) = (lspec.pre_mixer_norm, lw.input_norm.as_ref())
            {
                self.dispatch_rmsnorm(
                    &mut enc,
                    &self.residual,
                    norm_w,
                    &self.normed,
                    n_toks,
                    h,
                    norm_spec.eps,
                    norm_plus_one_flag(norm_spec.kind),
                );
            }

            // 2b. GQA attention mixer
            if let GenericMixerWeights::GqaAttn(aw) = &lw.mixer {
                let geom = AttnGeom::from_mixer(&lspec.mixer);
                let q_w_dim = geom.n_q * geom.head_dim;
                let kv_w_dim = geom.n_kv * geom.head_dim;

                let (qw, qn, qk) = bf16_linear_buf(&aw.q_proj, "q_proj")?;
                self.dispatch_gemm(
                    &mut enc,
                    qw,
                    &self.normed,
                    &self.q_buf,
                    n_toks,
                    qn,
                    qk,
                    false,
                    1.0,
                    0.0,
                );

                let (kw, kn, kk) = bf16_linear_buf(&aw.k_proj, "k_proj")?;
                self.dispatch_gemm(
                    &mut enc,
                    kw,
                    &self.normed,
                    &self.k_buf,
                    n_toks,
                    kn,
                    kk,
                    false,
                    1.0,
                    0.0,
                );

                let (vw, vn, vk) = bf16_linear_buf(&aw.v_proj, "v_proj")?;
                self.dispatch_gemm(
                    &mut enc,
                    vw,
                    &self.normed,
                    &self.v_buf,
                    n_toks,
                    vn,
                    vk,
                    false,
                    1.0,
                    0.0,
                );

                if let Some(ref gw) = aw.attn_gate_proj {
                    let (gb, gn, gk) = bf16_linear_buf(gw, "attn_gate_proj")?;
                    self.dispatch_gemm(
                        &mut enc,
                        gb,
                        &self.normed,
                        &self.gate_buf,
                        n_toks,
                        gn,
                        gk,
                        false,
                        1.0,
                        0.0,
                    );
                }

                let (rope_meta_buf, attn_meta_buf) = build_row_meta(kv)?;
                let (rope_mode, rot_dim, rope_theta) = match lspec.mixer {
                    MixerSpec::GqaAttn {
                        pos_enc:
                            PosEncSpec::Rope {
                                theta,
                                partial_rotary_factor,
                            },
                        head_dim,
                        ..
                    } => {
                        #[expect(
                            clippy::cast_sign_loss,
                            reason = "head_dim and partial_rotary_factor are validated positive"
                        )]
                        let rd = ((head_dim as f64) * partial_rotary_factor).round() as usize;
                        (1u32, rd.min(head_dim), theta as f32)
                    }
                    MixerSpec::GqaAttn {
                        pos_enc: PosEncSpec::None,
                        head_dim,
                        ..
                    } => (0u32, head_dim, 10_000.0_f32),
                    _ => (1u32, geom.head_dim, geom.rope_theta),
                };

                let (qk_norm_mode, qk_plus_one, qk_eps) = match geom.qk_norm {
                    QkNormSpec::None | QkNormSpec::L2Clip { .. } => (0u32, 0u32, 1e-6_f32),
                    QkNormSpec::RmsNorm { norm_kind, eps } => {
                        (1u32, norm_plus_one_flag(norm_kind), eps)
                    }
                    QkNormSpec::Weightless { eps, .. } => (2u32, 0u32, eps),
                };

                let rope_u = self.rt.create_uniform_init(
                    "rope_u",
                    &u32_bytes(&[
                        n_toks as u32,
                        geom.n_q as u32,
                        geom.n_kv as u32,
                        geom.head_dim as u32,
                        rot_dim as u32,
                        qk_norm_mode,
                        rope_mode,
                        qk_plus_one,
                        rope_theta.to_bits(),
                        qk_eps.to_bits(),
                        1.0_f32.to_bits(),
                        0,
                    ]),
                );
                encode_pass_dispatch(
                    &self.rt.device,
                    &mut enc,
                    &self.pipes.rope_qknorm_kv,
                    &[
                        &self.q_buf,
                        &self.k_buf,
                        &self.v_buf,
                        &self.qk_norm_pairs[idx],
                        &kv.k_cache,
                        &kv.v_cache,
                        &rope_meta_buf,
                        &rope_u,
                    ],
                    [(geom.n_q + geom.n_kv) as u32, n_toks as u32, 1],
                );

                let attn_softcap = 0.0_f32;
                let attn_u = self.rt.create_uniform_init(
                    "attn_u",
                    &u32_bytes(&[
                        n_toks as u32,
                        geom.n_q as u32,
                        geom.n_kv as u32,
                        geom.head_dim as u32,
                        geom.scale.to_bits(),
                        attn_softcap.to_bits(),
                        0,
                        0,
                    ]),
                );
                encode_pass_dispatch(
                    &self.rt.device,
                    &mut enc,
                    &self.pipes.gqa_attn,
                    &[
                        &self.q_buf,
                        &kv.k_cache,
                        &kv.v_cache,
                        &self.attn_out,
                        &attn_meta_buf,
                        &attn_u,
                    ],
                    [geom.n_q as u32, n_toks as u32, 1],
                );

                if aw.attn_gate_proj.is_some() {
                    self.dispatch_act_mul(
                        &mut enc,
                        &self.attn_out,
                        &self.gate_buf,
                        &self.q_buf,
                        n_toks * q_w_dim,
                        3,
                    );
                    let (ow, on, ok) = bf16_linear_buf(&aw.o_proj, "o_proj")?;
                    self.dispatch_gemm(
                        &mut enc,
                        ow,
                        &self.q_buf,
                        &self.sub_out,
                        n_toks,
                        on,
                        ok,
                        false,
                        1.0,
                        0.0,
                    );
                } else {
                    let (ow, on, ok) = bf16_linear_buf(&aw.o_proj, "o_proj")?;
                    self.dispatch_gemm(
                        &mut enc,
                        ow,
                        &self.attn_out,
                        &self.sub_out,
                        n_toks,
                        on,
                        ok,
                        false,
                        1.0,
                        0.0,
                    );
                }
                let _ = kv_w_dim;

                // Post-mixer norm (Gemma 2/3) + residual add
                if let (Some(post_ns), Some(post_w)) =
                    (lspec.post_mixer_norm, lw.post_attn_norm.as_ref())
                {
                    self.dispatch_rmsnorm(
                        &mut enc,
                        &self.sub_out,
                        post_w,
                        &self.normed,
                        n_toks,
                        h,
                        post_ns.eps,
                        norm_plus_one_flag(post_ns.kind),
                    );
                    self.dispatch_add_inplace(
                        &mut enc,
                        &self.residual,
                        &self.normed,
                        n_toks * h,
                        1.0,
                    );
                } else {
                    self.dispatch_add_inplace(
                        &mut enc,
                        &self.residual,
                        &self.sub_out,
                        n_toks * h,
                        1.0,
                    );
                }
            }

            // 2c. Dense FFN sublayer
            if let (Some(ffn_spec), Some(GenericFfnWeights::Dense(dw))) = (&lspec.ffn, &lw.ffn) {
                let pre_ffn_ns = lspec.pre_ffn_norm.unwrap_or(self.spec.final_norm);
                let pre_ffn_w = lw
                    .pre_ffn_norm
                    .as_ref()
                    .or(lw.post_attn_norm.as_ref())
                    .context("FFN layer missing pre_ffn_norm / post_attn_norm")?;
                self.dispatch_rmsnorm(
                    &mut enc,
                    &self.residual,
                    pre_ffn_w,
                    &self.normed,
                    n_toks,
                    h,
                    pre_ffn_ns.eps,
                    norm_plus_one_flag(pre_ffn_ns.kind),
                );

                match ffn_spec {
                    FfnSpec::DenseSwiGlu { intermediate_size } => {
                        let gate_w = dw.gate.as_ref().context("DenseSwiGlu missing gate_proj")?;
                        let (gb, gn, gk) = bf16_linear_buf(gate_w, "gate_proj")?;
                        self.dispatch_gemm(
                            &mut enc,
                            gb,
                            &self.normed,
                            &self.mlp_gate,
                            n_toks,
                            gn,
                            gk,
                            false,
                            1.0,
                            0.0,
                        );
                        let (ub, un, uk) = bf16_linear_buf(&dw.up, "up_proj")?;
                        self.dispatch_gemm(
                            &mut enc,
                            ub,
                            &self.normed,
                            &self.mlp_up,
                            n_toks,
                            un,
                            uk,
                            false,
                            1.0,
                            0.0,
                        );
                        let act_mode = u32::from(self.spec.final_norm.kind == NormKind::OnePlusW);
                        self.dispatch_act_mul(
                            &mut enc,
                            &self.mlp_gate,
                            &self.mlp_up,
                            &self.mlp_act,
                            n_toks * *intermediate_size,
                            act_mode,
                        );
                    }
                    FfnSpec::DenseRelu2 {
                        intermediate_size, ..
                    } => {
                        let (ub, un, uk) = bf16_linear_buf(&dw.up, "up_proj")?;
                        self.dispatch_gemm(
                            &mut enc,
                            ub,
                            &self.normed,
                            &self.mlp_gate,
                            n_toks,
                            un,
                            uk,
                            false,
                            1.0,
                            0.0,
                        );
                        self.dispatch_act_mul(
                            &mut enc,
                            &self.mlp_gate,
                            &self.mlp_gate,
                            &self.mlp_act,
                            n_toks * *intermediate_size,
                            2,
                        );
                    }
                    FfnSpec::Moe { .. } => bail!("MoE not yet enabled on WgpuDecoderBackend"),
                }

                let (db, dn, dk) = bf16_linear_buf(&dw.down, "down_proj")?;
                self.dispatch_gemm(
                    &mut enc,
                    db,
                    &self.mlp_act,
                    &self.sub_out,
                    n_toks,
                    dn,
                    dk,
                    false,
                    1.0,
                    0.0,
                );

                if let (Some(post_ns), Some(post_w)) =
                    (lspec.post_ffn_norm, lw.post_ffn_norm.as_ref())
                {
                    self.dispatch_rmsnorm(
                        &mut enc,
                        &self.sub_out,
                        post_w,
                        &self.normed,
                        n_toks,
                        h,
                        post_ns.eps,
                        norm_plus_one_flag(post_ns.kind),
                    );
                    self.dispatch_add_inplace(
                        &mut enc,
                        &self.residual,
                        &self.normed,
                        n_toks * h,
                        1.0,
                    );
                } else {
                    self.dispatch_add_inplace(
                        &mut enc,
                        &self.residual,
                        &self.sub_out,
                        n_toks * h,
                        1.0,
                    );
                }
            }
        }

        // 3. Final RMSNorm + LM Head + optional Argmax
        if compute_logits {
            let fn_w = self
                .final_norm
                .as_ref()
                .context("WgpuDecoderBackend missing final_norm")?;
            let lm_w = self
                .lm_head
                .as_ref()
                .context("WgpuDecoderBackend missing lm_head")?;
            let (lm_buf, lm_n, lm_k) = bf16_linear_buf(lm_w, "lm_head")?;
            let out_rows = if all_rows_logits { n_toks } else { 1 };
            ensure!(
                out_rows <= MAX_DECODER_LOGIT_ROWS,
                "requested {out_rows} logit rows > MAX_DECODER_LOGIT_ROWS"
            );

            if all_rows_logits || n_toks == 1 {
                self.dispatch_rmsnorm(
                    &mut enc,
                    &self.residual,
                    fn_w,
                    &self.lm_in,
                    out_rows,
                    h,
                    self.spec.final_norm.eps,
                    norm_plus_one_flag(self.spec.final_norm.kind),
                );
            } else {
                // Copy last row of `residual` -> `normed[0..h]` then RMSNorm into `lm_in[0..h]`
                let row_bytes = (h * 4) as u64;
                enc.copy_buffer_to_buffer(
                    &self.residual,
                    ((n_toks - 1) * h * 4) as u64,
                    &self.normed,
                    0,
                    row_bytes,
                );
                self.dispatch_rmsnorm(
                    &mut enc,
                    &self.normed,
                    fn_w,
                    &self.lm_in,
                    1,
                    h,
                    self.spec.final_norm.eps,
                    norm_plus_one_flag(self.spec.final_norm.kind),
                );
            }

            let out_scale = self.spec.lm_head.output_multiplier;
            let softcap = self.spec.lm_head.logit_softcap.unwrap_or(0.0_f32);
            self.dispatch_gemm(
                &mut enc,
                lm_buf,
                &self.lm_in,
                &self.logits_buf,
                out_rows,
                lm_n,
                lm_k,
                false,
                out_scale,
                softcap,
            );

            if run_argmax {
                let arg_u = self.rt.create_uniform_init(
                    "arg_u",
                    &u32_bytes(&[out_rows as u32, self.spec.vocab as u32, 0, 0]),
                );
                encode_pass_dispatch(
                    &self.rt.device,
                    &mut enc,
                    &self.pipes.argmax_rows,
                    &[&self.logits_buf, &self.argmax_buf, &arg_u],
                    [out_rows as u32, 1, 1],
                );
            }
        }

        self.rt.queue.submit(Some(enc.finish()));
        let _ = &self.row_meta_buf;
        Ok(())
    }

    fn read_logits(&self, rows: usize) -> Result<Vec<f32>> {
        let bytes = self
            .rt
            .read_buffer_blocking(&self.logits_buf, (rows * self.spec.vocab * 4) as u64)?;
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect())
    }

    fn read_argmax(&self, rows: usize) -> Result<Vec<u32>> {
        let bytes = self
            .rt
            .read_buffer_blocking(&self.argmax_buf, (rows * 4) as u64)?;
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c))
            .collect())
    }

    fn swa_snapshot_layout(&self, _slot: usize) -> (usize, usize) {
        (self.num_swa_layers, self.swa_slot_bytes)
    }

    fn copy_swa_snapshot_to_host(
        &mut self,
        slot: usize,
        snap: &mut SwaPrefixSnapshot,
    ) -> Result<()> {
        let mut swa_idx = 0usize;
        for kv in &self.kv_caches {
            if kv.window == 0 {
                continue;
            }
            let byte_len = (kv.slot_f32_elems * 4) as u64;
            let src_off = (slot as u64) * byte_len;
            let k_tmp = self.rt.create_storage_empty("swa_k_snap", byte_len);
            let v_tmp = self.rt.create_storage_empty("swa_v_snap", byte_len);
            let mut enc = self
                .rt
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            enc.copy_buffer_to_buffer(&kv.k_cache, src_off, &k_tmp, 0, byte_len);
            enc.copy_buffer_to_buffer(&kv.v_cache, src_off, &v_tmp, 0, byte_len);
            self.rt.queue.submit(Some(enc.finish()));
            let k_bytes = self.rt.read_buffer_blocking(&k_tmp, byte_len)?;
            let v_bytes = self.rt.read_buffer_blocking(&v_tmp, byte_len)?;
            if swa_idx < snap.swa_k.len() {
                snap.swa_k[swa_idx] = k_bytes;
                snap.swa_v[swa_idx] = v_bytes;
            }
            swa_idx += 1;
        }
        Ok(())
    }

    fn restore_swa_snapshot_from_host(
        &mut self,
        slot: usize,
        snap: &SwaPrefixSnapshot,
    ) -> Result<()> {
        let mut swa_idx = 0usize;
        for kv in &self.kv_caches {
            if kv.window == 0 {
                continue;
            }
            let byte_len = (kv.slot_f32_elems * 4) as u64;
            let dst_off = (slot as u64) * byte_len;
            if swa_idx < snap.swa_k.len() && snap.swa_k[swa_idx].len() as u64 == byte_len {
                self.rt
                    .queue
                    .write_buffer(&kv.k_cache, dst_off, &snap.swa_k[swa_idx]);
                self.rt
                    .queue
                    .write_buffer(&kv.v_cache, dst_off, &snap.swa_v[swa_idx]);
            }
            swa_idx += 1;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decoder_engine::GenericCpuDecoderModel;
    use siphon::{BatchModel, SamplingParams};

    #[test]
    fn wgpu_vs_cpu_end_to_end_qwen3_bf16_and_prefix_reuse_parity() {
        let tmp = tempfile::tempdir().expect("tempdir");
        crate::decoder_engine::cpu::tests::write_synthetic_qwen3_bf16_ckpt_for_test(tmp.path());

        let mut cpu = GenericCpuDecoderModel::load(tmp.path(), 128, 4).expect("cpu load");
        let mut wgpu = GenericWgpuDecoderModel::load(tmp.path(), 128, 4).expect("wgpu load");

        let prompt = [1u32, 7, 13, 21, 5, 3];
        let (cpu_logits, c0) = cpu.prefill_cached(&prompt).expect("cpu prefill");
        let (gpu_logits, g0) = wgpu.prefill_cached(&prompt).expect("wgpu prefill");
        assert_eq!(c0, 0);
        assert_eq!(g0, 0);

        let max_err = cpu_logits
            .iter()
            .zip(&gpu_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_err < 1e-2,
            "Qwen3 BF16 wgpu vs cpu prefill max_err={max_err}"
        );

        // 4 greedy decode steps must match exact token IDs!
        let mut c_tok = cpu.step_greedy(*prompt.last().unwrap()).unwrap();
        let mut g_tok = wgpu.step_greedy(*prompt.last().unwrap()).unwrap();
        assert_eq!(c_tok, g_tok, "decode step 0 token mismatch");
        for step in 1..4 {
            c_tok = cpu.step_greedy(c_tok).unwrap();
            g_tok = wgpu.step_greedy(g_tok).unwrap();
            assert_eq!(c_tok, g_tok, "decode step {step} token mismatch");
        }

        // Prefix KV cache reuse: fork after token 4 -> both reuse 4 cached tokens identically!
        let fork = [1u32, 7, 13, 21, 9, 11];
        let (c_fork, cc) = cpu.prefill_cached(&fork).expect("cpu fork");
        let (g_fork, gc) = wgpu.prefill_cached(&fork).expect("wgpu fork");
        assert_eq!(cc, 4);
        assert_eq!(gc, 4);
        let fork_err = c_fork
            .iter()
            .zip(&g_fork)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(fork_err < 1e-2, "prefix-reused fork max_err={fork_err}");

        // Continuous batching across 2 concurrent slots!
        let c_s0 = cpu
            .prefill_slot(0, &[2, 4, 6], SamplingParams::GREEDY)
            .unwrap();
        let g_s0 = wgpu
            .prefill_slot(0, &[2, 4, 6], SamplingParams::GREEDY)
            .unwrap();
        let c_s1 = cpu
            .prefill_slot(1, &[8, 10, 12, 14], SamplingParams::GREEDY)
            .unwrap();
        let g_s1 = wgpu
            .prefill_slot(1, &[8, 10, 12, 14], SamplingParams::GREEDY)
            .unwrap();
        assert_eq!(c_s0, g_s0);
        assert_eq!(c_s1, g_s1);
        let c_b = cpu
            .step_batch(
                &[0, 1],
                &[c_s0, c_s1],
                &[SamplingParams::GREEDY, SamplingParams::GREEDY],
            )
            .unwrap();
        let g_b = wgpu
            .step_batch(
                &[0, 1],
                &[g_s0, g_s1],
                &[SamplingParams::GREEDY, SamplingParams::GREEDY],
            )
            .unwrap();
        assert_eq!(c_b, g_b, "batched decode mismatch");
    }
}
