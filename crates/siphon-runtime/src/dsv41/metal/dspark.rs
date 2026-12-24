//! GPU-resident built-in DSpark drafter (`mtp.0..N`) on Apple Silicon Metal.

use std::sync::Arc;

use anyhow::{Result, ensure};

use super::engine::{Dsv41MetalEngine, MetalDsparkSource};
use super::kernels::{Dsv41MetalKernels, MetalMoeCsrScratch};
use super::weights::{
    MetalDsparkLayerWeights, MetalHeadWeight, MetalLinearWeight, MetalShardPool, MetalSlice,
    load_bf16_table_from_host, load_bf16_table_from_reader,
};
use super::{f32_slice_to_bf16_bits, u32_slice_as_bytes};
use crate::dsv41::cpu::sigmoid_f32;
use crate::dsv41::quant_manifest::Dsv41QuantManifest;
use crate::dsv41::weights::SafetensorsShardIndex;
use crate::dsv41::{DSparkDraftOutput, Dsv41Config};
use crate::host_sampling::splitmix64;
use crate::metal::device::{MetalBuffer, MetalCmdEncoder, MetalDevice};
use crate::prompt_lookup::DEFAULT_TILE8_MAX_DRAFT;

/// Built-in DeepSeek-V4.1 DSpark drafter (`mtp.0..N`) executing on Apple Silicon Metal in a
/// single batched command buffer per draft round.
pub struct Dsv41MetalDSpark {
    dev: Arc<MetalDevice>,
    main_proj: MetalLinearWeight,
    main_norm: MetalSlice,
    layers: Vec<MetalDsparkLayerWeights>,
    final_norm: MetalSlice,
    markov_embed: MetalSlice,
    markov_head: MetalHeadWeight,
    conf_proj: MetalSlice,
    window_kv: Vec<MetalBuffer>,
    kv_len: usize,
    max_bsz: usize,
    // Pre-allocated scratch buffers.
    commit_cap: usize,
    commit_proj_raw: MetalBuffer,
    commit_main_x: MetalBuffer,
    commit_mkv_raw: MetalBuffer,
    commit_mkv_normed: MetalBuffer,
    commit_pos_ids: MetalBuffer,
    tok_ids: MetalBuffer,
    pos_ids: MetalBuffer,
    h: MetalBuffer,
    h_alt: MetalBuffer,
    h_normed: MetalBuffer,
    pre_mix: MetalBuffer,
    mixes_bf16: MetalBuffer,
    mixes_f32: MetalBuffer,
    attn_pre: MetalBuffer,
    attn_post: MetalBuffer,
    attn_comb: MetalBuffer,
    ffn_pre: MetalBuffer,
    ffn_post: MetalBuffer,
    ffn_comb: MetalBuffer,
    pre_collapsed: MetalBuffer,
    x_in: MetalBuffer,
    sub_out: MetalBuffer,
    qr_raw: MetalBuffer,
    qr: MetalBuffer,
    q: MetalBuffer,
    draft_kv_raw: MetalBuffer,
    draft_kv: MetalBuffer,
    attn_o: MetalBuffer,
    wo_proj: MetalBuffer,
    wo_g_in: MetalBuffer,
    wo_g_out: MetalBuffer,
    kv_cat: MetalBuffer,
    idxs: MetalBuffer,
    router_logits_bf16: MetalBuffer,
    router_logits_f32: MetalBuffer,
    topk_ids: MetalBuffer,
    topk_weights: MetalBuffer,
    csr: MetalMoeCsrScratch,
    expert_hidden: MetalBuffer,
    sh_gate: MetalBuffer,
    sh_up: MetalBuffer,
    sh_act: MetalBuffer,
    sh_out: MetalBuffer,
    x_slots: MetalBuffer,
    x_normed: MetalBuffer,
    base_logits_bf16: MetalBuffer,
    base_logits_f32: MetalBuffer,
    markov_emb: MetalBuffer,
    markov_bias_bf16: MetalBuffer,
    markov_bias_f32: MetalBuffer,
    slot_logits_f32: MetalBuffer,
    draft_toks: MetalBuffer,
    conf: MetalBuffer,
    top1_probs: MetalBuffer,
    top2_toks: MetalBuffer,
    top2_probs: MetalBuffer,
    return_stochastic_logits: bool,
}

impl Dsv41MetalDSpark {
    /// Loads `mtp.0..N` weights onto the same Metal device as `engine` and pre-allocates all
    /// SWA ring & draft scratch buffers.
    #[expect(
        clippy::too_many_lines,
        reason = "loads mtp.0..N weights (in-memory or zero-copy mmap) and pre-allocates Metal scratch buffers"
    )]
    pub fn new(engine: &Dsv41MetalEngine) -> Result<Self> {
        let cfg = engine.config();
        let dev = Arc::clone(&engine.dev);
        let dspark_src = engine
            .dspark_source
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("Dsv41MetalDSpark requires loaded mtp layers"))?;
        ensure!(
            cfg.dspark_block_size > 0 && cfg.num_nextn_predict_layers > 0,
            "Dsv41MetalDSpark requires dspark_block_size > 0 and num_nextn_predict_layers > 0"
        );
        ensure!(
            engine.embed.is_some() && engine.head.is_some(),
            "Dsv41MetalDSpark requires embed and head on target engine"
        );

        let d = cfg.hidden_size;
        let hc = cfg.hc_mult;
        let hd = cfg.head_dim;
        let nh = cfg.num_attention_heads;
        let win = cfg.sliding_window;
        #[expect(clippy::manual_clamp, reason = "exact tile-8 draft block cap")]
        let bsz = cfg
            .dspark_block_size
            .max(DEFAULT_TILE8_MAX_DRAFT)
            .min(DEFAULT_TILE8_MAX_DRAFT);
        let inter = cfg.moe_intermediate_size;
        let mix_hc = (2 + hc) * hc;
        let mrank = cfg.dspark_markov_rank;
        let vocab = cfg.vocab_size;
        let group_in = (nh / cfg.o_groups) * hd;
        let int8_markov = engine.options.int8_lm_head;

        let mut main_proj_opt: Option<MetalLinearWeight> = None;
        let mut main_norm_opt: Option<MetalSlice> = None;
        let mut final_norm_opt: Option<MetalSlice> = None;
        let mut markov_embed_opt: Option<MetalSlice> = None;
        let mut markov_head_opt: Option<MetalHeadWeight> = None;
        let mut conf_proj_opt: Option<MetalSlice> = None;
        let mut layers: Vec<MetalDsparkLayerWeights> = Vec::new();
        let mut window_kv: Vec<MetalBuffer> = Vec::new();

        match dspark_src {
            MetalDsparkSource::InMemory(mtps) => {
                let n_mtp = mtps.len();
                for (m, mtp) in mtps.iter().enumerate() {
                    if m == 0 {
                        main_proj_opt = Some(MetalLinearWeight::from_host(
                            &dev,
                            mtp.main_proj
                                .as_ref()
                                .ok_or_else(|| anyhow::anyhow!("mtp.0 missing main_proj"))?,
                        )?);
                        main_norm_opt = Some(MetalSlice::from_u16(
                            &dev,
                            &f32_slice_to_bf16_bits(
                                mtp.main_norm
                                    .as_ref()
                                    .ok_or_else(|| anyhow::anyhow!("mtp.0 missing main_norm"))?,
                            ),
                        )?);
                    }
                    layers.push(MetalDsparkLayerWeights::from_host(&dev, mtp, cfg)?);
                    window_kv.push(dev.alloc_buffer(win * hd * size_of::<u16>())?);
                    if m + 1 == n_mtp {
                        final_norm_opt = Some(MetalSlice::from_u16(
                            &dev,
                            &f32_slice_to_bf16_bits(
                                mtp.final_norm
                                    .as_ref()
                                    .ok_or_else(|| anyhow::anyhow!("last mtp missing norm"))?,
                            ),
                        )?);
                        let markov = mtp
                            .markov_head
                            .as_ref()
                            .ok_or_else(|| anyhow::anyhow!("last mtp missing markov_head"))?;
                        markov_embed_opt = Some(load_bf16_table_from_host(&dev, &markov.embed)?);
                        markov_head_opt =
                            Some(MetalHeadWeight::from_host(&dev, &markov.head, int8_markov)?);
                        let conf_head = mtp
                            .confidence_head
                            .as_ref()
                            .ok_or_else(|| anyhow::anyhow!("last mtp missing confidence_head"))?;
                        conf_proj_opt = Some(MetalSlice::from_f32(&dev, &conf_head.proj)?);
                    }
                }
            }
            MetalDsparkSource::StreamingDir(dir) => {
                let mut reader = SafetensorsShardIndex::open(dir)?;
                let manifest = Dsv41QuantManifest::load_optional(dir)?;
                let mut pool = MetalShardPool::new_for_dir(engine.options.nocopy_mmap, dir);
                let n_mtp = cfg.num_nextn_predict_layers;
                for m in 0..n_mtp {
                    let p = format!("mtp.{m}");
                    let (n_exp_m, _) = cfg.moe_counts_for_layer(cfg.num_hidden_layers + m);
                    let mtp_spec = manifest.as_ref().and_then(|mf| mf.mtp_layers.get(&m));
                    if m == 0 {
                        main_proj_opt = Some(MetalLinearWeight::from_reader(
                            &dev,
                            &mut pool,
                            &mut reader,
                            &format!("{p}.main_proj"),
                        )?);
                        main_norm_opt = Some(pool.load_bf16_vec(
                            &dev,
                            &mut reader,
                            &format!("{p}.main_norm.weight"),
                        )?);
                    }
                    layers.push(MetalDsparkLayerWeights::from_reader(
                        &dev,
                        &mut pool,
                        &mut reader,
                        &p,
                        n_exp_m,
                        cfg,
                        mtp_spec,
                    )?);
                    window_kv.push(dev.alloc_buffer(win * hd * size_of::<u16>())?);
                    if m + 1 == n_mtp {
                        final_norm_opt = Some(pool.load_bf16_vec(
                            &dev,
                            &mut reader,
                            &format!("{p}.norm.weight"),
                        )?);
                        markov_embed_opt = Some(load_bf16_table_from_reader(
                            &dev,
                            &mut pool,
                            &mut reader,
                            &format!("{p}.markov_head.embed"),
                        )?);
                        markov_head_opt = Some(MetalHeadWeight::from_reader(
                            &dev,
                            &mut pool,
                            &mut reader,
                            &format!("{p}.markov_head.head"),
                            int8_markov,
                        )?);
                        conf_proj_opt = Some(pool.load_f32_slice(
                            &dev,
                            &mut reader,
                            &format!("{p}.confidence_head.proj.weight"),
                        )?);
                    }
                }
            }
        }

        let main_proj = main_proj_opt.ok_or_else(|| anyhow::anyhow!("missing mtp.0 main_proj"))?;
        let main_norm = main_norm_opt.ok_or_else(|| anyhow::anyhow!("missing mtp.0 main_norm"))?;
        let final_norm =
            final_norm_opt.ok_or_else(|| anyhow::anyhow!("missing last mtp final_norm"))?;
        let markov_embed =
            markov_embed_opt.ok_or_else(|| anyhow::anyhow!("missing last mtp markov_embed"))?;
        let markov_head =
            markov_head_opt.ok_or_else(|| anyhow::anyhow!("missing last mtp markov_head"))?;
        let conf_proj =
            conf_proj_opt.ok_or_else(|| anyhow::anyhow!("missing last mtp conf_proj"))?;

        let (n_exp, topk_exp) = cfg.moe_counts_for_layer(cfg.num_hidden_layers);
        let commit_cap = bsz.max(16);
        let n_mtp_alloc = layers.len().max(1);

        Ok(Self {
            main_proj,
            main_norm,
            layers,
            final_norm,
            markov_embed,
            markov_head,
            conf_proj,
            window_kv,
            kv_len: 0,
            max_bsz: bsz,
            commit_cap,
            commit_proj_raw: dev.alloc_buffer(commit_cap * d * size_of::<u16>())?,
            commit_main_x: dev.alloc_buffer(commit_cap * d * size_of::<u16>())?,
            commit_mkv_raw: dev.alloc_buffer(n_mtp_alloc * commit_cap * hd * size_of::<u16>())?,
            commit_mkv_normed: dev
                .alloc_buffer(n_mtp_alloc * commit_cap * hd * size_of::<u16>())?,
            commit_pos_ids: dev.alloc_buffer(commit_cap * size_of::<u32>())?,
            tok_ids: dev.alloc_buffer(bsz * size_of::<u32>())?,
            pos_ids: dev.alloc_buffer((bsz + 1) * size_of::<u32>())?,
            h: dev.alloc_buffer(bsz * hc * d * size_of::<u16>())?,
            h_alt: dev.alloc_buffer(bsz * hc * d * size_of::<u16>())?,
            h_normed: dev.alloc_buffer(bsz * hc * d * size_of::<u16>())?,
            pre_mix: dev.alloc_buffer(bsz * hc * size_of::<f32>())?,
            mixes_bf16: dev.alloc_buffer(bsz * mix_hc * size_of::<u16>())?,
            mixes_f32: dev.alloc_buffer(bsz * (mix_hc + 1) * 4 * size_of::<f32>())?,
            attn_pre: dev.alloc_buffer(bsz * hc * size_of::<f32>())?,
            attn_post: dev.alloc_buffer(bsz * hc * size_of::<f32>())?,
            attn_comb: dev.alloc_buffer(bsz * hc * hc * size_of::<f32>())?,
            ffn_pre: dev.alloc_buffer(bsz * hc * size_of::<f32>())?,
            ffn_post: dev.alloc_buffer(bsz * hc * size_of::<f32>())?,
            ffn_comb: dev.alloc_buffer(bsz * hc * hc * size_of::<f32>())?,
            pre_collapsed: dev.alloc_buffer(bsz * d * size_of::<u16>())?,
            x_in: dev.alloc_buffer(bsz * d * size_of::<u16>())?,
            sub_out: dev.alloc_buffer(bsz * d * size_of::<u16>())?,
            qr_raw: dev.alloc_buffer(bsz * cfg.q_lora_rank * size_of::<u16>())?,
            qr: dev.alloc_buffer(bsz * cfg.q_lora_rank * size_of::<u16>())?,
            q: dev.alloc_buffer(bsz * nh * hd * size_of::<u16>())?,
            draft_kv_raw: dev.alloc_buffer(bsz * hd * size_of::<u16>())?,
            draft_kv: dev.alloc_buffer(bsz * hd * size_of::<u16>())?,
            attn_o: dev.alloc_buffer(bsz * nh * hd * size_of::<u16>())?,
            wo_proj: dev.alloc_buffer(bsz * cfg.o_groups * cfg.o_lora_rank * size_of::<u16>())?,
            wo_g_in: dev.alloc_buffer(bsz * group_in * size_of::<u16>())?,
            wo_g_out: dev.alloc_buffer(bsz * cfg.o_lora_rank * size_of::<u16>())?,
            kv_cat: dev.alloc_buffer((win + bsz) * hd * size_of::<u16>())?,
            idxs: dev.alloc_buffer(bsz * (win + bsz) * size_of::<i32>())?,
            router_logits_bf16: dev.alloc_buffer(bsz * n_exp.max(1) * size_of::<u16>())?,
            router_logits_f32: dev.alloc_buffer(bsz * n_exp.max(1) * size_of::<f32>())?,
            topk_ids: dev.alloc_buffer(bsz * topk_exp.max(1) * size_of::<u32>())?,
            topk_weights: dev.alloc_buffer(bsz * topk_exp.max(1) * size_of::<f32>())?,
            csr: MetalMoeCsrScratch::new(&dev, bsz, topk_exp.max(1), d, inter)?,
            expert_hidden: dev.alloc_buffer(bsz * topk_exp.max(1) * inter * size_of::<u16>())?,
            sh_gate: dev.alloc_buffer(bsz * inter * size_of::<u16>())?,
            sh_up: dev.alloc_buffer(bsz * inter * size_of::<u16>())?,
            sh_act: dev.alloc_buffer(bsz * inter * size_of::<u16>())?,
            sh_out: dev.alloc_buffer(bsz * d * size_of::<u16>())?,
            x_slots: dev.alloc_buffer(bsz * d * size_of::<u16>())?,
            x_normed: dev.alloc_buffer(bsz * d * size_of::<u16>())?,
            base_logits_bf16: dev.alloc_buffer(bsz * vocab * size_of::<u16>())?,
            base_logits_f32: dev.alloc_buffer(bsz * vocab * size_of::<f32>())?,
            markov_emb: dev.alloc_buffer(mrank.max(1) * size_of::<u16>())?,
            markov_bias_bf16: dev.alloc_buffer(vocab * size_of::<u16>())?,
            markov_bias_f32: dev.alloc_buffer(vocab * size_of::<f32>())?,
            slot_logits_f32: dev.alloc_buffer(vocab * size_of::<f32>())?,
            draft_toks: dev.alloc_buffer((bsz + 1) * size_of::<u32>())?,
            conf: dev.alloc_buffer(bsz * size_of::<f32>())?,
            top1_probs: dev.alloc_buffer(bsz * size_of::<f32>())?,
            top2_toks: dev.alloc_buffer(bsz * size_of::<u32>())?,
            top2_probs: dev.alloc_buffer(bsz * size_of::<f32>())?,
            return_stochastic_logits: true,
            dev,
        })
    }

    /// Controls whether stochastic (`temperature > 0`) drafting copies per-slot FP32 logits back
    /// to host memory in [`DSparkDraftOutput::logits`].
    ///
    /// Enabled (`true`) by default for exact coupled verification; disabling it (`false`) skips
    /// both the per-slot device copy and the `bsz * vocab * 4 B` host allocation.
    pub fn set_return_stochastic_logits(&mut self, enabled: bool) {
        self.return_stochastic_logits = enabled;
    }

    /// Returns whether stochastic drafting copies per-slot FP32 logits back to host memory.
    #[must_use]
    pub const fn return_stochastic_logits(&self) -> bool {
        self.return_stochastic_logits
    }

    #[must_use]
    pub fn gpu_bytes(&self) -> u64 {
        let mut acc = self.main_proj.mem_accum();
        acc.add_slice(&self.main_norm);
        acc.add_slice(&self.final_norm);
        acc.add_slice(&self.markov_embed);
        acc.add(self.markov_head.mem_accum());
        acc.add_slice(&self.conf_proj);
        for l in &self.layers {
            acc.add(l.mem_accum());
        }
        let rings: u64 = self.window_kv.iter().map(|b| b.len() as u64).sum();
        let scratch = (self.commit_proj_raw.len()
            + self.commit_main_x.len()
            + self.commit_mkv_raw.len()
            + self.commit_mkv_normed.len()
            + self.commit_pos_ids.len()
            + self.h.len()
            + self.h_alt.len()
            + self.h_normed.len()
            + self.pre_mix.len()
            + self.q.len()
            + self.attn_o.len()
            + self.kv_cat.len()
            + self.base_logits_bf16.len()
            + self.base_logits_f32.len()
            + self.slot_logits_f32.len()) as u64
            + self.csr.gpu_bytes();
        acc.copied + acc.mmap + rings + scratch
    }

    pub fn reset(&mut self) {
        for buf in &mut self.window_kv {
            buf.zero();
        }
        self.kv_len = 0;
    }

    fn ensure_commit_cap(&mut self, cfg: &Dsv41Config, n_rows: usize) -> Result<()> {
        if n_rows <= self.commit_cap {
            return Ok(());
        }
        let next = n_rows.next_power_of_two().max(self.commit_cap * 2);
        let d = cfg.hidden_size;
        let hd = cfg.head_dim;
        let n_mtp_alloc = self.layers.len().max(1);
        self.commit_proj_raw = self.dev.alloc_buffer(next * d * size_of::<u16>())?;
        self.commit_main_x = self.dev.alloc_buffer(next * d * size_of::<u16>())?;
        self.commit_mkv_raw = self
            .dev
            .alloc_buffer(n_mtp_alloc * next * hd * size_of::<u16>())?;
        self.commit_mkv_normed = self
            .dev
            .alloc_buffer(n_mtp_alloc * next * hd * size_of::<u16>())?;
        self.commit_pos_ids = self.dev.alloc_buffer(next * size_of::<u32>())?;
        self.commit_cap = next;
        Ok(())
    }

    pub fn seed_prefill_metal(
        &mut self,
        engine: &Dsv41MetalEngine,
        main_hidden_buf: &MetalBuffer,
        seq_len: usize,
    ) -> Result<()> {
        self.reset();
        self.commit_accepted_metal(engine, main_hidden_buf, seq_len, 0)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "parallelizes 3-layer DSpark SWA commit waves across a single concurrent command buffer"
    )]
    pub fn commit_accepted_metal(
        &mut self,
        engine: &Dsv41MetalEngine,
        accepted_main_hiddens: &MetalBuffer,
        n_accepted: usize,
        start_pos: usize,
    ) -> Result<()> {
        if n_accepted == 0 {
            return Ok(());
        }
        let cfg = engine.config();
        let d = cfg.hidden_size;
        let hd = cfg.head_dim;
        let win = cfg.sliding_window;
        let rope_dim = cfg.qk_rope_head_dim;
        let kernels = &engine.kernels;

        self.ensure_commit_cap(cfg, n_accepted)?;
        {
            engine
                .swa_rope
                .lock()
                .expect("swa_rope lock")
                .ensure_len(&self.dev, start_pos + n_accepted + 1)?;
        }
        let rope = engine.swa_rope.lock().expect("swa_rope lock");
        let pos_ids: Vec<u32> = (0..n_accepted).map(|t| (start_pos + t) as u32).collect();
        let pb = u32_slice_as_bytes(&pos_ids);
        self.commit_pos_ids.as_bytes_mut()[..pb.len()].copy_from_slice(pb);

        let use_serial = std::env::var_os("SIPHON_METAL_SERIAL").is_some();
        let mut cmd = if use_serial {
            self.dev.begin_cmd()?
        } else {
            self.dev.begin_cmd_concurrent()?
        };
        kernels.dispatch_linear(
            &mut cmd,
            &self.main_proj,
            (accepted_main_hiddens, 0),
            (&self.commit_proj_raw, 0),
            n_accepted,
        )?;
        cmd.memory_barrier();
        kernels.dispatch_rmsnorm(
            &mut cmd,
            (&self.commit_proj_raw, 0),
            self.main_norm.as_binding(),
            (&self.commit_main_x, 0),
            cfg.rms_norm_eps,
            d,
            n_accepted,
        );
        cmd.memory_barrier();
        let mkv_stride = (n_accepted * hd * size_of::<u16>()) as u64;
        for (m, layer) in self.layers.iter().enumerate() {
            kernels.dispatch_linear(
                &mut cmd,
                &layer.wkv,
                (&self.commit_main_x, 0),
                (&self.commit_mkv_raw, m as u64 * mkv_stride),
                n_accepted,
            )?;
        }
        cmd.memory_barrier();
        for (m, layer) in self.layers.iter().enumerate() {
            let off = m as u64 * mkv_stride;
            kernels.dispatch_rmsnorm(
                &mut cmd,
                (&self.commit_mkv_raw, off),
                layer.kv_norm.as_binding(),
                (&self.commit_mkv_normed, off),
                cfg.rms_norm_eps,
                hd,
                n_accepted,
            );
        }
        cmd.memory_barrier();
        for m in 0..self.layers.len() {
            let off = m as u64 * mkv_stride;
            kernels.dispatch_rope_partial(
                &mut cmd,
                (&self.commit_mkv_normed, off),
                (&rope.cos, 0),
                (&rope.sin, 0),
                (&self.commit_pos_ids, 0),
                n_accepted,
                1,
                hd,
                rope_dim,
                false,
            );
        }
        cmd.memory_barrier();
        for m in 0..self.layers.len() {
            let off = m as u64 * mkv_stride;
            kernels.glue.write_swa_ring_bf16(
                &mut cmd,
                (&self.commit_mkv_normed, off),
                (&self.window_kv[m], 0),
                start_pos,
                n_accepted,
                win,
                hd,
            );
        }
        cmd.commit_and_wait()?;
        drop(rope);
        self.kv_len = self.kv_len.max(start_pos + n_accepted);
        Ok(())
    }

    fn encode_markov_bias_add(
        &self,
        kernels: &Dsv41MetalKernels,
        cmd: &mut MetalCmdEncoder,
        base_slot_off: u64,
        vocab: usize,
    ) -> Result<()> {
        match &self.markov_head {
            MetalHeadWeight::Linear(lin) => {
                kernels.dispatch_linear(
                    cmd,
                    lin,
                    (&self.markov_emb, 0),
                    (&self.markov_bias_bf16, 0),
                    1,
                )?;
                cmd.memory_barrier();
                kernels.glue.add_f32_bf16_to_f32(
                    cmd,
                    (&self.base_logits_f32, base_slot_off),
                    (&self.markov_bias_bf16, 0),
                    (&self.slot_logits_f32, 0),
                    vocab,
                );
            }
            MetalHeadWeight::Int8Rowwise {
                weight,
                scale,
                out_dim,
                in_dim,
            } => {
                if in_dim.is_multiple_of(128) {
                    kernels.fp8_fast.gemv_int8_rowwise_add_base_f32(
                        cmd,
                        (&self.markov_emb, 0),
                        weight.as_binding(),
                        scale.as_binding(),
                        (&self.base_logits_f32, base_slot_off),
                        (&self.slot_logits_f32, 0),
                        *out_dim,
                        *in_dim,
                    );
                } else {
                    kernels.dispatch_gemv_int8_rowwise_f32(
                        cmd,
                        (&self.markov_emb, 0),
                        weight.as_binding(),
                        scale.as_binding(),
                        (&self.markov_bias_f32, 0),
                        1,
                        *out_dim,
                        *in_dim,
                    );
                    cmd.memory_barrier();
                    kernels.glue.add_f32_f32_to_f32(
                        cmd,
                        (&self.base_logits_f32, base_slot_off),
                        (&self.markov_bias_f32, 0),
                        (&self.slot_logits_f32, 0),
                        vocab,
                    );
                }
            }
        }
        Ok(())
    }

    #[expect(clippy::too_many_arguments, reason = "DSpark draft block signature")]
    pub fn draft_block_metal(
        &mut self,
        engine: &Dsv41MetalEngine,
        anchor_tok: u32,
        anchor_main_hidden: &MetalBuffer,
        last_pos: usize,
        temperature: f32,
        adaptive_conf_threshold: Option<f32>,
        rng: &mut u64,
    ) -> Result<DSparkDraftOutput> {
        self.draft_block_metal_with_len(
            engine,
            anchor_tok,
            anchor_main_hidden,
            last_pos,
            engine.config().dspark_block_size,
            temperature,
            adaptive_conf_threshold,
            rng,
        )
    }

    #[expect(clippy::too_many_arguments, reason = "DSpark draft block signature")]
    pub fn draft_block_metal_with_len(
        &mut self,
        engine: &Dsv41MetalEngine,
        anchor_tok: u32,
        anchor_main_hidden: &MetalBuffer,
        last_pos: usize,
        draft_len: usize,
        temperature: f32,
        adaptive_conf_threshold: Option<f32>,
        rng: &mut u64,
    ) -> Result<DSparkDraftOutput> {
        self.draft_block_metal_with_pending(
            engine,
            anchor_tok,
            anchor_main_hidden,
            last_pos,
            draft_len,
            temperature,
            adaptive_conf_threshold,
            rng,
            None,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "single-command-buffer Metal DSpark commit+draft block across MTP layers, base LM head, fused Markov loop, and optional confidence head"
    )]
    pub(super) fn draft_block_metal_with_pending(
        &mut self,
        engine: &Dsv41MetalEngine,
        anchor_tok: u32,
        anchor_main_hidden: &MetalBuffer,
        last_pos: usize,
        draft_len: usize,
        temperature: f32,
        adaptive_conf_threshold: Option<f32>,
        rng: &mut u64,
        pending_commit: Option<(&MetalBuffer, usize, usize)>,
    ) -> Result<DSparkDraftOutput> {
        let cfg = engine.config();
        let kernels = &engine.kernels;
        let d = cfg.hidden_size;
        let hc = cfg.hc_mult;
        let hd = cfg.head_dim;
        let nh = cfg.num_attention_heads;
        let qr_dim = cfg.q_lora_rank;
        let rope_dim = cfg.qk_rope_head_dim;
        let win = cfg.sliding_window;
        let inter = cfg.moe_intermediate_size;
        let bsz = draft_len.clamp(1, self.max_bsz);
        let vocab = cfg.vocab_size;
        let mrank = cfg.dspark_markov_rank;
        let scale = 1.0 / (hd as f32).sqrt();
        let is_greedy = temperature <= 0.0;

        let embed = engine
            .embed
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("Dsv41MetalDSpark requires embed"))?;
        let head = engine
            .head
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("Dsv41MetalDSpark requires head"))?;

        let mut max_rope_len = last_pos + bsz + 2;
        if let Some((_, n_acc, c_start)) = pending_commit
            && n_acc > 0
        {
            self.ensure_commit_cap(cfg, n_acc)?;
            max_rope_len = max_rope_len.max(c_start + n_acc + 1);
            let c_pos_ids: Vec<u32> = (0..n_acc).map(|t| (c_start + t) as u32).collect();
            let cpb = u32_slice_as_bytes(&c_pos_ids);
            self.commit_pos_ids.as_bytes_mut()[..cpb.len()].copy_from_slice(cpb);
        }
        {
            engine
                .swa_rope
                .lock()
                .expect("swa_rope lock")
                .ensure_len(&self.dev, max_rope_len)?;
        }
        let rope = engine.swa_rope.lock().expect("swa_rope lock");

        // Prepare host inputs before opening `cmd`.
        let mut tok_ids_h = vec![cfg.dspark_noise_token_id; bsz];
        tok_ids_h[0] = anchor_tok;
        embed.prepare_host_inputs(&tok_ids_h, &mut self.tok_ids, &mut self.x_in, d)?;
        let pos_ids_h: Vec<u32> = (0..=bsz).map(|s| (last_pos + s) as u32).collect();
        let pb = u32_slice_as_bytes(&pos_ids_h);
        self.pos_ids.as_bytes_mut()[..pb.len()].copy_from_slice(pb);
        self.draft_toks.as_bytes_mut()[..4].copy_from_slice(&anchor_tok.to_le_bytes());

        let valid_ring = (last_pos + 1).min(win);
        let total_kv = valid_ring + bsz;
        let draft_pos_off = size_of::<u32>() as u64;
        let row_bytes = (hd * size_of::<u16>()) as u64;

        let use_serial = std::env::var_os("SIPHON_METAL_SERIAL").is_some();
        let mut cmd = if use_serial {
            self.dev.begin_cmd()?
        } else {
            self.dev.begin_cmd_concurrent()?
        };

        // Init wave: embed gather || init_pre_mix || fill_dense_kv_idxs || (optional folded commit or anchor main_proj).
        embed.encode_gather_expand(
            kernels,
            &mut cmd,
            bsz,
            &self.tok_ids,
            &self.x_in,
            &self.h,
            hc,
            d,
        );
        kernels
            .glue
            .init_pre_mix_f32(&mut cmd, (&self.pre_mix, 0), bsz, hc);
        kernels
            .glue
            .fill_dense_kv_idxs(&mut cmd, (&self.idxs, 0), bsz, total_kv, total_kv, false);

        if let Some((taps_buf, n_acc, c_start)) = pending_commit
            && n_acc > 0
        {
            kernels.dispatch_linear(
                &mut cmd,
                &self.main_proj,
                (taps_buf, 0),
                (&self.commit_proj_raw, 0),
                n_acc,
            )?;
            cmd.memory_barrier();
            kernels.dispatch_rmsnorm(
                &mut cmd,
                (&self.commit_proj_raw, 0),
                self.main_norm.as_binding(),
                (&self.commit_main_x, 0),
                cfg.rms_norm_eps,
                d,
                n_acc,
            );
            cmd.memory_barrier();
            let mkv_stride = (n_acc * hd * size_of::<u16>()) as u64;
            for (m, layer) in self.layers.iter().enumerate() {
                kernels.dispatch_linear(
                    &mut cmd,
                    &layer.wkv,
                    (&self.commit_main_x, 0),
                    (&self.commit_mkv_raw, m as u64 * mkv_stride),
                    n_acc,
                )?;
            }
            cmd.memory_barrier();
            for (m, layer) in self.layers.iter().enumerate() {
                let off = m as u64 * mkv_stride;
                kernels.dispatch_rmsnorm(
                    &mut cmd,
                    (&self.commit_mkv_raw, off),
                    layer.kv_norm.as_binding(),
                    (&self.commit_mkv_normed, off),
                    cfg.rms_norm_eps,
                    hd,
                    n_acc,
                );
            }
            cmd.memory_barrier();
            for m in 0..self.layers.len() {
                let off = m as u64 * mkv_stride;
                kernels.dispatch_rope_partial(
                    &mut cmd,
                    (&self.commit_mkv_normed, off),
                    (&rope.cos, 0),
                    (&rope.sin, 0),
                    (&self.commit_pos_ids, 0),
                    n_acc,
                    1,
                    hd,
                    rope_dim,
                    false,
                );
            }
            cmd.memory_barrier();
            for m in 0..self.layers.len() {
                let off = m as u64 * mkv_stride;
                kernels.glue.write_swa_ring_bf16(
                    &mut cmd,
                    (&self.commit_mkv_normed, off),
                    (&self.window_kv[m], 0),
                    c_start,
                    n_acc,
                    win,
                    hd,
                );
            }
            cmd.memory_barrier();
            self.kv_len = self.kv_len.max(c_start + n_acc);
        }

        // Skip redundant 131 MB `main_proj` + 3x anchor `wkv` when `last_pos` is already resident
        // in `window_kv[m]` from `prefill` or `commit_accepted_metal`!
        let need_anchor_kv = self.kv_len <= last_pos;
        if need_anchor_kv {
            kernels.dispatch_linear(
                &mut cmd,
                &self.main_proj,
                (anchor_main_hidden, 0),
                (&self.commit_proj_raw, 0),
                1,
            )?;
            cmd.memory_barrier();
            kernels.dispatch_rmsnorm(
                &mut cmd,
                (&self.commit_proj_raw, 0),
                self.main_norm.as_binding(),
                (&self.commit_main_x, 0),
                cfg.rms_norm_eps,
                d,
                1,
            );
            cmd.memory_barrier();
        } else if pending_commit.is_none() {
            cmd.memory_barrier();
        }

        let anchor_slot = last_pos % win;
        let can_fuse_mhc_hc4 = hc == 4 && d.is_multiple_of(4);
        let skip_x_slots = adaptive_conf_threshold.is_none();
        let mut prev_fused_attn_pre = false;
        let mut final_norm_fused = false;
        let n_mtp_layers = self.layers.len();
        for (m, layer) in self.layers.iter().enumerate() {
            let (cur_pm, next_pm) = if m.is_multiple_of(2) {
                (&self.pre_mix, &self.ffn_pre)
            } else {
                (&self.ffn_pre, &self.pre_mix)
            };

            // Wave A: (optional anchor wkv) || hc_attn proj || (optional mhc_pre_rmsnorm(attn)).
            if need_anchor_kv {
                kernels.dispatch_linear(
                    &mut cmd,
                    &layer.wkv,
                    (&self.commit_main_x, 0),
                    (&self.commit_mkv_raw, 0),
                    1,
                )?;
            }
            kernels.encode_hc_proj(
                &mut cmd,
                &engine.ones_hc_dim,
                &self.h,
                &layer.hc_attn,
                &self.h_normed,
                &self.mixes_bf16,
                &self.mixes_f32,
                bsz,
                hc,
                d,
                cfg.rms_norm_eps,
            )?;
            if prev_fused_attn_pre {
                // `x_in` is already ready from previous layer's fused `mhc_post+pre_rmsnorm`;
                // overlap `wq_a` + `draft wkv` concurrently with `hc_proj` before `hc_sinkhorn`.
                kernels.dispatch_linear(
                    &mut cmd,
                    &layer.wq_a,
                    (&self.x_in, 0),
                    (&self.qr_raw, 0),
                    bsz,
                )?;
                kernels.dispatch_linear(
                    &mut cmd,
                    &layer.wkv,
                    (&self.x_in, 0),
                    (&self.draft_kv_raw, 0),
                    bsz,
                )?;
                cmd.memory_barrier();
            } else {
                kernels.dispatch_mhc_pre_rmsnorm(
                    &mut cmd,
                    (&self.h, 0),
                    (cur_pm, 0),
                    layer.attn_norm.as_binding(),
                    (&self.pre_collapsed, 0),
                    (&self.x_in, 0),
                    bsz,
                    hc,
                    d,
                    cfg.rms_norm_eps,
                );
                cmd.memory_barrier();
            }

            // Wave B: (optional anchor kv_norm) || hc_attn sinkhorn || (wq_a || draft wkv if not already run).
            if need_anchor_kv {
                kernels.dispatch_rmsnorm(
                    &mut cmd,
                    (&self.commit_mkv_raw, 0),
                    layer.kv_norm.as_binding(),
                    (&self.commit_mkv_normed, 0),
                    cfg.rms_norm_eps,
                    hd,
                    1,
                );
            }
            kernels.encode_hc_sinkhorn(
                &mut cmd,
                &layer.hc_attn,
                &self.mixes_f32,
                &self.attn_pre,
                &self.attn_post,
                &self.attn_comb,
                bsz,
                hc,
                d,
                cfg.hc_sinkhorn_iters,
                cfg.hc_eps,
                cfg.rms_norm_eps,
            );
            if !prev_fused_attn_pre {
                kernels.dispatch_linear(
                    &mut cmd,
                    &layer.wq_a,
                    (&self.x_in, 0),
                    (&self.qr_raw, 0),
                    bsz,
                )?;
                kernels.dispatch_linear(
                    &mut cmd,
                    &layer.wkv,
                    (&self.x_in, 0),
                    (&self.draft_kv_raw, 0),
                    bsz,
                )?;
                cmd.memory_barrier();
            }

            // Wave C: (optional anchor rope) || q_norm || draft kv_norm.
            if need_anchor_kv {
                kernels.dispatch_rope_partial(
                    &mut cmd,
                    (&self.commit_mkv_normed, 0),
                    (&rope.cos, 0),
                    (&rope.sin, 0),
                    (&self.pos_ids, 0),
                    1,
                    1,
                    hd,
                    rope_dim,
                    false,
                );
            }
            kernels.dispatch_rmsnorm(
                &mut cmd,
                (&self.qr_raw, 0),
                layer.q_norm.as_binding(),
                (&self.qr, 0),
                cfg.rms_norm_eps,
                qr_dim,
                bsz,
            );
            kernels.dispatch_rmsnorm(
                &mut cmd,
                (&self.draft_kv_raw, 0),
                layer.kv_norm.as_binding(),
                (&self.draft_kv, 0),
                cfg.rms_norm_eps,
                hd,
                bsz,
            );
            cmd.memory_barrier();

            // Wave D: (optional anchor copy OR window_kv -> kv_cat copy) || fused wq_b+RoPE(q) || draft rope.
            if need_anchor_kv {
                kernels.fused.copy_bytes_u32(
                    &mut cmd,
                    (&self.commit_mkv_normed, 0),
                    (&self.window_kv[m], anchor_slot as u64 * row_bytes),
                    row_bytes as usize,
                );
            } else {
                kernels.fused.copy_bytes_u32(
                    &mut cmd,
                    (&self.window_kv[m], 0),
                    (&self.kv_cat, 0),
                    valid_ring * row_bytes as usize,
                );
            }
            let fused_wq_b_rope = match &layer.wq_b {
                MetalLinearWeight::Fp8B32Ue8m0 {
                    weight,
                    scale: w_sc,
                    out_dim,
                    in_dim,
                    s_stride,
                } => kernels.fp8_fast.try_gemm_2r_bf16_rope(
                    &mut cmd,
                    (&self.qr, 0),
                    weight.as_binding(),
                    w_sc.as_binding(),
                    (&self.q, 0),
                    (&rope.cos, 0),
                    (&rope.sin, 0),
                    (&self.pos_ids, draft_pos_off),
                    bsz,
                    *out_dim,
                    *in_dim,
                    *s_stride,
                    hd,
                    rope_dim,
                ),
                MetalLinearWeight::Nvfp4 {
                    weight,
                    scale: w_sc,
                    gs2,
                    out_dim,
                    in_dim,
                } => kernels.nvfp4_fast.try_gemm_4r_bf16_rope(
                    &mut cmd,
                    (&self.qr, 0),
                    weight.as_binding(),
                    w_sc.as_binding(),
                    (&self.q, 0),
                    (&rope.cos, 0),
                    (&rope.sin, 0),
                    (&self.pos_ids, draft_pos_off),
                    bsz,
                    *out_dim,
                    *in_dim,
                    *gs2,
                    hd,
                    rope_dim,
                ),
                MetalLinearWeight::Bf16 { .. } => false,
            };
            if !fused_wq_b_rope {
                kernels.dispatch_linear(&mut cmd, &layer.wq_b, (&self.qr, 0), (&self.q, 0), bsz)?;
            }
            kernels.dispatch_rope_partial(
                &mut cmd,
                (&self.draft_kv, 0),
                (&rope.cos, 0),
                (&rope.sin, 0),
                (&self.pos_ids, draft_pos_off),
                bsz,
                1,
                hd,
                rope_dim,
                false,
            );
            cmd.memory_barrier();

            // Wave E: (optional rope(q)) || (optional window_kv copy) || stage draft_kv -> kv_cat.
            if !fused_wq_b_rope {
                kernels.dispatch_rope_partial(
                    &mut cmd,
                    (&self.q, 0),
                    (&rope.cos, 0),
                    (&rope.sin, 0),
                    (&self.pos_ids, draft_pos_off),
                    bsz,
                    nh,
                    hd,
                    rope_dim,
                    false,
                );
            }
            if need_anchor_kv {
                kernels.fused.copy_bytes_u32(
                    &mut cmd,
                    (&self.window_kv[m], 0),
                    (&self.kv_cat, 0),
                    valid_ring * row_bytes as usize,
                );
            }
            kernels.fused.copy_bytes_u32(
                &mut cmd,
                (&self.draft_kv, 0),
                (&self.kv_cat, valid_ring as u64 * row_bytes),
                bsz * row_bytes as usize,
            );
            cmd.memory_barrier();

            kernels.dispatch_sparse_kv_attn_sink(
                &mut cmd,
                (&self.q, 0),
                (&self.kv_cat, 0),
                (&self.idxs, 0),
                layer.attn_sink.as_binding(),
                (&self.attn_o, 0),
                bsz,
                nh,
                hd,
                total_kv,
                total_kv,
                scale,
            );
            cmd.memory_barrier();
            kernels.dispatch_rope_partial(
                &mut cmd,
                (&self.attn_o, 0),
                (&rope.cos, 0),
                (&rope.sin, 0),
                (&self.pos_ids, draft_pos_off),
                bsz,
                nh,
                hd,
                rope_dim,
                true,
            );
            cmd.memory_barrier();
            kernels.run_grouped_wo(
                &mut cmd,
                &layer.wo_a,
                &layer.wo_b,
                &self.attn_o,
                &self.wo_proj,
                &self.wo_g_in,
                &self.wo_g_out,
                &self.sub_out,
                bsz,
                nh,
                hd,
                cfg.o_groups,
                cfg.o_lora_rank,
                None,
            )?;
            cmd.memory_barrier();

            // FFN/MoE sub-block (`h -> h_alt -> h`): fuse `mhc_post_attn + mhc_pre_rmsnorm(ffn)`
            // and overlap `hc_ffn` proj + Sinkhorn with MoE waves!
            let (_, topk_exp) = cfg.moe_counts_for_layer(cfg.num_hidden_layers + m);
            let shared_in_sh_out = if can_fuse_mhc_hc4 {
                kernels.macro_fused.mhc_post_and_pre_rmsnorm_hc4_bf16(
                    &mut cmd,
                    (&self.h, 0),
                    (&self.sub_out, 0),
                    (&self.sub_out, 0),
                    (&self.attn_post, 0),
                    (&self.attn_comb, 0),
                    (&self.attn_pre, 0),
                    layer.ffn_norm.as_binding(),
                    (&self.h_alt, 0),
                    (&self.x_in, 0),
                    bsz,
                    d,
                    false,
                    cfg.rms_norm_eps,
                );
                cmd.memory_barrier();
                kernels.encode_hc_proj(
                    &mut cmd,
                    &engine.ones_hc_dim,
                    &self.h_alt,
                    &layer.hc_ffn,
                    &self.h_normed,
                    &self.mixes_bf16,
                    &self.mixes_f32,
                    bsz,
                    hc,
                    d,
                    cfg.rms_norm_eps,
                )?;
                kernels.run_moe_inner(
                    &engine.dev,
                    &mut cmd,
                    &layer.ffn,
                    None,
                    &engine.absvq_cbs,
                    &self.x_in,
                    &self.router_logits_bf16,
                    &self.router_logits_f32,
                    &mut self.topk_ids,
                    &self.topk_weights,
                    &self.csr,
                    &self.expert_hidden,
                    &self.sh_gate,
                    &self.sh_up,
                    &self.sh_act,
                    &self.sh_out,
                    &self.sub_out,
                    bsz,
                    d,
                    inter,
                    topk_exp,
                    cfg.scoring_func,
                    cfg.gate_temp,
                    cfg.norm_topk_prob,
                    cfg.routed_scaling_factor,
                    cfg.swiglu_limit,
                    Some((
                        &layer.hc_ffn,
                        &self.mixes_f32,
                        next_pm,
                        &self.ffn_post,
                        &self.ffn_comb,
                        hc,
                        cfg.hc_sinkhorn_iters,
                        cfg.hc_eps,
                        cfg.rms_norm_eps,
                    )),
                    None,
                )?
            } else {
                kernels.dispatch_mhc_post(
                    &mut cmd,
                    (&self.h, 0),
                    (&self.sub_out, 0),
                    (&self.attn_post, 0),
                    (&self.attn_comb, 0),
                    (&self.h_alt, 0),
                    bsz,
                    hc,
                    d,
                );
                cmd.memory_barrier();
                kernels.encode_hc_proj(
                    &mut cmd,
                    &engine.ones_hc_dim,
                    &self.h_alt,
                    &layer.hc_ffn,
                    &self.h_normed,
                    &self.mixes_bf16,
                    &self.mixes_f32,
                    bsz,
                    hc,
                    d,
                    cfg.rms_norm_eps,
                )?;
                kernels.dispatch_mhc_pre_rmsnorm(
                    &mut cmd,
                    (&self.h_alt, 0),
                    (&self.attn_pre, 0),
                    layer.ffn_norm.as_binding(),
                    (&self.pre_collapsed, 0),
                    (&self.x_in, 0),
                    bsz,
                    hc,
                    d,
                    cfg.rms_norm_eps,
                );
                cmd.memory_barrier();
                kernels.encode_hc_sinkhorn(
                    &mut cmd,
                    &layer.hc_ffn,
                    &self.mixes_f32,
                    next_pm,
                    &self.ffn_post,
                    &self.ffn_comb,
                    bsz,
                    hc,
                    d,
                    cfg.hc_sinkhorn_iters,
                    cfg.hc_eps,
                    cfg.rms_norm_eps,
                );
                kernels.run_moe(
                    &engine.dev,
                    &mut cmd,
                    &layer.ffn,
                    None,
                    &engine.absvq_cbs,
                    &self.x_in,
                    &self.router_logits_bf16,
                    &self.router_logits_f32,
                    &mut self.topk_ids,
                    &self.topk_weights,
                    &self.csr,
                    &self.expert_hidden,
                    &self.sh_gate,
                    &self.sh_up,
                    &self.sh_act,
                    &self.sh_out,
                    &self.sub_out,
                    bsz,
                    d,
                    inter,
                    topk_exp,
                    cfg.scoring_func,
                    cfg.gate_temp,
                    cfg.norm_topk_prob,
                    cfg.routed_scaling_factor,
                    cfg.swiglu_limit,
                    None,
                )?
            };
            cmd.memory_barrier();
            if can_fuse_mhc_hc4 && m + 1 < n_mtp_layers {
                kernels.macro_fused.mhc_post_and_pre_rmsnorm_hc4_bf16(
                    &mut cmd,
                    (&self.h_alt, 0),
                    (&self.sub_out, 0),
                    (&self.sh_out, 0),
                    (&self.ffn_post, 0),
                    (&self.ffn_comb, 0),
                    (next_pm, 0),
                    self.layers[m + 1].attn_norm.as_binding(),
                    (&self.h, 0),
                    (&self.x_in, 0),
                    bsz,
                    d,
                    shared_in_sh_out,
                    cfg.rms_norm_eps,
                );
                prev_fused_attn_pre = true;
            } else if can_fuse_mhc_hc4 && m + 1 == n_mtp_layers && skip_x_slots {
                kernels.macro_fused.mhc_post_and_pre_rmsnorm_hc4_bf16(
                    &mut cmd,
                    (&self.h_alt, 0),
                    (&self.sub_out, 0),
                    (&self.sh_out, 0),
                    (&self.ffn_post, 0),
                    (&self.ffn_comb, 0),
                    (next_pm, 0),
                    self.final_norm.as_binding(),
                    (&self.h, 0),
                    (&self.x_normed, 0),
                    bsz,
                    d,
                    shared_in_sh_out,
                    cfg.rms_norm_eps,
                );
                prev_fused_attn_pre = false;
                final_norm_fused = true;
            } else {
                if shared_in_sh_out {
                    kernels.glue.mhc_post_add2_bf16(
                        &mut cmd,
                        (&self.h_alt, 0),
                        (&self.sub_out, 0),
                        (&self.sh_out, 0),
                        (&self.ffn_post, 0),
                        (&self.ffn_comb, 0),
                        (&self.h, 0),
                        bsz,
                        hc,
                        d,
                    );
                } else {
                    kernels.dispatch_mhc_post(
                        &mut cmd,
                        (&self.h_alt, 0),
                        (&self.sub_out, 0),
                        (&self.ffn_post, 0),
                        (&self.ffn_comb, 0),
                        (&self.h, 0),
                        bsz,
                        hc,
                        d,
                    );
                }
                prev_fused_attn_pre = false;
            }
            cmd.memory_barrier();
        }

        // Final collapse -> `x_slots` (unnormed, needed by confidence head!) + `x_normed` -> base LM head.
        if !final_norm_fused {
            let final_pm = if self.layers.len().is_multiple_of(2) {
                &self.pre_mix
            } else {
                &self.ffn_pre
            };
            kernels.dispatch_mhc_pre(
                &mut cmd,
                (&self.h, 0),
                (final_pm, 0),
                (&self.x_slots, 0),
                bsz,
                hc,
                d,
            );
            cmd.memory_barrier();
            kernels.dispatch_rmsnorm(
                &mut cmd,
                (&self.x_slots, 0),
                self.final_norm.as_binding(),
                (&self.x_normed, 0),
                cfg.rms_norm_eps,
                d,
                bsz,
            );
            cmd.memory_barrier();
        }
        kernels.dispatch_head_to_f32(
            &mut cmd,
            head,
            (&self.x_normed, 0),
            (&self.base_logits_bf16, 0),
            (&self.base_logits_f32, 0),
            bsz,
        )?;
        cmd.memory_barrier();

        if is_greedy {
            let need_conf = adaptive_conf_threshold.is_some();
            for s in 0..bsz {
                let prev_off = (s * size_of::<u32>()) as u64;
                let next_off = ((s + 1) * size_of::<u32>()) as u64;
                let base_slot_off = (s * vocab * size_of::<f32>()) as u64;
                let x_slot_off = (s * d * size_of::<u16>()) as u64;

                kernels.glue.embed_gather_expand_bf16(
                    &mut cmd,
                    self.markov_embed.as_binding(),
                    (&self.draft_toks, prev_off),
                    (&self.markov_emb, 0),
                    1,
                    1,
                    mrank,
                );
                cmd.memory_barrier();
                if need_conf {
                    kernels.glue.dspark_confidence_dot(
                        &mut cmd,
                        (&self.x_slots, x_slot_off),
                        (&self.markov_emb, 0),
                        self.conf_proj.as_binding(),
                        (&self.conf, 0),
                        d,
                        mrank,
                        s,
                    );
                }
                self.encode_markov_bias_add(kernels, &mut cmd, base_slot_off, vocab)?;
                cmd.memory_barrier();
                kernels.glue.top2_softmax_probs_f32(
                    &mut cmd,
                    (&self.slot_logits_f32, 0),
                    (&self.draft_toks, next_off),
                    (&self.top1_probs, 0),
                    (&self.top2_toks, 0),
                    (&self.top2_probs, 0),
                    vocab,
                    s,
                );
                if s + 1 < bsz {
                    cmd.memory_barrier();
                }
            }
            cmd.commit_and_wait()?;
            drop(rope);
            self.kv_len = self.kv_len.max(last_pos + 1);

            let mut tokens = self.draft_toks.as_u32()[1..=bsz].to_vec();
            let mut confidence: Vec<f32> = if need_conf {
                self.conf.as_f32()[..bsz]
                    .iter()
                    .map(|&c| sigmoid_f32(c))
                    .collect()
            } else {
                vec![1.0; bsz]
            };
            let mut top1_probs = self.top1_probs.as_f32()[..bsz].to_vec();
            let mut top2_tokens = self.top2_toks.as_u32()[..bsz].to_vec();
            let mut top2_probs = self.top2_probs.as_f32()[..bsz].to_vec();

            if let Some(thr) = adaptive_conf_threshold
                && let Some(cut) = confidence.iter().position(|&c| c < thr)
            {
                let keep = cut.max(1);
                tokens.truncate(keep);
                confidence.truncate(keep);
                top1_probs.truncate(keep);
                top2_tokens.truncate(keep);
                top2_probs.truncate(keep);
            }
            return Ok(DSparkDraftOutput {
                tokens,
                logits: Vec::new(),
                confidence,
                top1_probs,
                top2_tokens,
                top2_probs,
            });
        }

        // Single-submit GPU Gumbel-Max stochastic Markov sampling path.
        let need_conf = adaptive_conf_threshold.is_some();
        let need_logits = self.return_stochastic_logits;
        let inv_temp = 1.0_f32 / temperature.max(1e-6);
        let seed = splitmix64(rng);
        let seed_lo = seed as u32;
        let seed_hi = (seed >> 32) as u32;
        let slot_bytes = vocab * size_of::<f32>();

        for s in 0..bsz {
            let prev_off = (s * size_of::<u32>()) as u64;
            let next_off = ((s + 1) * size_of::<u32>()) as u64;
            let base_slot_off = (s * slot_bytes) as u64;
            let x_slot_off = (s * d * size_of::<u16>()) as u64;

            kernels.glue.embed_gather_expand_bf16(
                &mut cmd,
                self.markov_embed.as_binding(),
                (&self.draft_toks, prev_off),
                (&self.markov_emb, 0),
                1,
                1,
                mrank,
            );
            cmd.memory_barrier();
            if need_conf {
                kernels.glue.dspark_confidence_dot(
                    &mut cmd,
                    (&self.x_slots, x_slot_off),
                    (&self.markov_emb, 0),
                    self.conf_proj.as_binding(),
                    (&self.conf, 0),
                    d,
                    mrank,
                    s,
                );
            }
            self.encode_markov_bias_add(kernels, &mut cmd, base_slot_off, vocab)?;
            cmd.memory_barrier();
            kernels.glue.gumbel_sample_softmax_prob_f32(
                &mut cmd,
                (&self.slot_logits_f32, 0),
                (&self.draft_toks, next_off),
                (&self.top1_probs, 0),
                vocab,
                s,
                inv_temp,
                seed_lo,
                seed_hi,
            );
            if need_logits {
                // Reuse the already-consumed `base_logits_f32[s]` row to hold slot `s` final
                // post-Markov logits (parallel with `gumbel_sample_softmax_prob_f32`: both only
                // read `slot_logits_f32` and write disjoint buffers).
                kernels.fused.copy_bytes_u32(
                    &mut cmd,
                    (&self.slot_logits_f32, 0),
                    (&self.base_logits_f32, base_slot_off),
                    slot_bytes,
                );
            }
            if s + 1 < bsz {
                cmd.memory_barrier();
            }
        }
        cmd.commit_and_wait()?;
        drop(rope);
        self.kv_len = self.kv_len.max(last_pos + 1);

        let mut tokens = self.draft_toks.as_u32()[1..=bsz].to_vec();
        let mut confidence: Vec<f32> = if need_conf {
            self.conf.as_f32()[..bsz]
                .iter()
                .map(|&c| sigmoid_f32(c))
                .collect()
        } else {
            vec![1.0; bsz]
        };
        let mut top1_probs = self.top1_probs.as_f32()[..bsz].to_vec();

        let keep = if let Some(thr) = adaptive_conf_threshold
            && let Some(cut) = confidence.iter().position(|&c| c < thr)
        {
            cut.max(1)
        } else {
            bsz
        };
        tokens.truncate(keep);
        confidence.truncate(keep);
        top1_probs.truncate(keep);

        let logits = if need_logits {
            let all = self.base_logits_f32.as_f32();
            (0..keep)
                .map(|s| all[s * vocab..(s + 1) * vocab].to_vec())
                .collect()
        } else {
            Vec::new()
        };

        Ok(DSparkDraftOutput {
            tokens,
            logits,
            confidence,
            top1_probs,
            top2_tokens: Vec::new(),
            top2_probs: Vec::new(),
        })
    }
}
