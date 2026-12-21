//! Full-GPU `wgpu` inference backend powered by Laminar's optimized WGSL 1.0 shader suite
//! (`laminar_core::dsl::lower_wgsl::emit_webgpu_llm_shaders()`).
//!
//! Optimizations:
//!   - 4 rows / 128-thread WG (32-lane coalesced SIMD-group per row) with 5 KiB `x_tile` SMEM
//!   - Fused `Q4_0` epilogues (`ReLU²` on `c_fc`, residual `alpha * out` on `c_proj` / `mlp.c_proj`)
//!   - Head-major KV cache `[layer, n_kv_head, max_seq, head_dim]` + 16x16 coalesced FlashAttention
//!   - GPU-chained multi-token greedy decode (`forward_greedy_chunk`, up to 16 tokens per `mapAsync`!)
//!     using dynamic uniform offsets + indirect `wte_lookup_q8_0_indirect` + slotted `argmax_f32`
//!     so even Firefox's 100ms `POLL_TIME_MS` timer achieves 100+ tok/s!

use wgpu::util::DeviceExt;

use crate::manifest::Manifest;

const UNIFORM_STRIDE: usize = 256;
pub const MAX_CHAIN: usize = 16;

struct Pipelines {
    wte_lookup_ind: wgpu::ComputePipeline,
    x0_skip: wgpu::ComputePipeline,
    rmsnorm: wgpu::ComputePipeline,
    q4_matvec_fused: wgpu::ComputePipeline,
    q8_matvec: wgpu::ComputePipeline,
    rope_qknorm_vres_kv: wgpu::ComputePipeline,
    gqa_attn_gate: wgpu::ComputePipeline,
    argmax_f32: wgpu::ComputePipeline,
}

struct LayerBindGroups {
    x0_skip_bg: Option<wgpu::BindGroup>,
    c_attn_bg: wgpu::BindGroup,
    rope_bg: wgpu::BindGroup,
    attn_bg: wgpu::BindGroup,
    c_proj_add_bg: wgpu::BindGroup,
    c_fc_relu2_bg: wgpu::BindGroup,
    mlp_proj_add_bg: wgpu::BindGroup,
    rope_u_off: usize,
    attn_u_off: usize,
    v_lam_f32_off: u32,
    gate_f32_off: u32,
}

pub struct WgpuBackend {
    pub adapter_name: String,
    manifest: Manifest,
    max_seq: usize,
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipes: Pipelines,
    wte_ind_bg: wgpu::BindGroup,
    rms_bg: wgpu::BindGroup,
    lm_head_bg: wgpu::BindGroup,
    argmax_bg: wgpu::BindGroup,
    layers: Vec<LayerBindGroups>,
    step_uniform_stride: usize,
    dyn_uniform_buf: wgpu::Buffer,
    dyn_uniform_cpu: Vec<u8>,
    logits_buf: wgpu::Buffer,
    staging_buf: wgpu::Buffer,
    tok_buf: wgpu::Buffer,
    tok_staging: wgpu::Buffer,
    wte_q_off: u32,
    wte_s_off: u32,
    pos: usize,
    firefox_kick: bool,
}

fn compile_pipe(
    device: &wgpu::Device,
    label: &str,
    src: &str,
) -> (wgpu::ComputePipeline, wgpu::BindGroupLayout) {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(src.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });
    let bgl = pipeline.get_bind_group_layout(0);
    (pipeline, bgl)
}

fn compile_pipe_dyn(
    device: &wgpu::Device,
    label: &str,
    src: &str,
    storage_rw: &[bool],
    uniform_size: u64,
) -> (wgpu::ComputePipeline, wgpu::BindGroupLayout) {
    let mut entries: Vec<wgpu::BindGroupLayoutEntry> = storage_rw
        .iter()
        .enumerate()
        .map(|(i, &rw)| wgpu::BindGroupLayoutEntry {
            binding: i as u32,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: !rw },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        })
        .collect();
    entries.push(wgpu::BindGroupLayoutEntry {
        binding: storage_rw.len() as u32,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: true,
            min_binding_size: std::num::NonZeroU64::new(uniform_size),
        },
        count: None,
    });
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries: &entries,
    });
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[&bgl],
        push_constant_ranges: &[],
    });
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(src.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(&pl),
        module: &module,
        entry_point: Some("main"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });
    (pipeline, bgl)
}

fn make_bg(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::BindGroupLayout,
    entries: &[wgpu::BindingResource<'_>],
) -> wgpu::BindGroup {
    let bg_entries: Vec<wgpu::BindGroupEntry<'_>> = entries
        .iter()
        .enumerate()
        .map(|(i, res)| wgpu::BindGroupEntry {
            binding: i as u32,
            resource: res.clone(),
        })
        .collect();
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout,
        entries: &bg_entries,
    })
}

fn u32_uniform(device: &wgpu::Device, label: &str, vals: &[u32]) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::cast_slice(vals),
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    })
}

impl WgpuBackend {
    pub async fn new(
        manifest: Manifest,
        raw_shards: &[Vec<u8>],
        max_seq: usize,
    ) -> Result<Self, String> {
        #[cfg(target_arch = "wasm32")]
        let backends = wgpu::Backends::BROWSER_WEBGPU;
        #[cfg(not(target_arch = "wasm32"))]
        let backends = wgpu::Backends::PRIMARY;

        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends,
            ..Default::default()
        });
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            })
            .await
            .ok_or_else(|| "WebGPU adapter unavailable".to_owned())?;

        let info = adapter.get_info();
        let adapter_name = if info.name.trim().is_empty() {
            format!("{:?}", info.backend)
        } else {
            format!("{} ({:?})", info.name, info.backend)
        };
        let lim = adapter.limits();

        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("laminar-web-infer"),
                    required_features: wgpu::Features::empty(),
                    required_limits: wgpu::Limits {
                        max_storage_buffer_binding_size: lim.max_storage_buffer_binding_size,
                        max_buffer_size: lim.max_buffer_size,
                        max_storage_buffers_per_shader_stage: lim
                            .max_storage_buffers_per_shader_stage
                            .min(8),
                        ..wgpu::Limits::default()
                    },
                    memory_hints: wgpu::MemoryHints::Performance,
                },
                None,
            )
            .await
            .map_err(|e| format!("request_device failed: {e}"))?;

        let cfg = &manifest.config;
        let max_seq = max_seq.min(cfg.seq_len);
        let d = cfg.n_embd;
        let hd = d / cfg.n_head;
        let kv_dim = cfg.n_kv_head * hd;

        let shard_bufs: Vec<wgpu::Buffer> = raw_shards
            .iter()
            .enumerate()
            .map(|(si, bytes)| {
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(&format!("shard_{si}")),
                    contents: bytes,
                    usage: wgpu::BufferUsages::STORAGE,
                })
            })
            .collect();

        let mk_storage = |label: &str, f32_len: usize| -> wgpu::Buffer {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: ((f32_len * 4) as u64).max(16),
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };

        let x_buf = mk_storage("x", d);
        let x0_buf = mk_storage("x0", d);
        let h_buf = mk_storage("h", d);
        let qkv_buf = mk_storage("qkv", d + 2 * kv_dim);
        let v0_buf = mk_storage("v0", kv_dim);
        let k_cache = mk_storage("k_cache", cfg.n_layer * max_seq * kv_dim);
        let v_cache = mk_storage("v_cache", cfg.n_layer * max_seq * kv_dim);
        let attn_y_buf = mk_storage("attn_y", d);
        let mlp_h_buf = mk_storage("mlp_h", cfg.mlp_hidden);
        let logits_buf = mk_storage("logits", cfg.vocab_size);
        let staging_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("logits_staging"),
            size: (cfg.vocab_size * 4) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        // tok_buf holds [first_tok, out_0, out_1, ..., out_{MAX_CHAIN-1}] for GPU-chained decode!
        let tok_buf = mk_storage("tok_ring", MAX_CHAIN + 2);
        let tok_staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tok_staging"),
            size: ((MAX_CHAIN * 4) as u64).max(16),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let sh = laminar_core::dsl::lower_wgsl::emit_webgpu_llm_shaders();
        let (wte_lookup_ind, wte_ind_bgl) = compile_pipe_dyn(
            &device,
            "wte_lookup_q8_0_indirect",
            sh.wte_lookup_q8_0_indirect,
            &[false, false, true, true],
            16,
        );
        let (x0_skip, x0_bgl) = compile_pipe(&device, "x0_skip", sh.x0_skip);
        let (rmsnorm, rms_bgl) = compile_pipe(&device, "rmsnorm", sh.rmsnorm);
        let (q4_matvec_fused, q4f_bgl) =
            compile_pipe(&device, "q4_0_matvec_fused", sh.q4_0_matvec_fused);
        let (q8_matvec, q8_bgl) = compile_pipe(&device, "q8_0_matvec", sh.q8_0_matvec);
        let (rope_qknorm_vres_kv, rope_bgl) = compile_pipe_dyn(
            &device,
            "rope_qknorm_vres_kv",
            sh.rope_qknorm_vres_kv,
            &[true, true, true, true, false],
            32,
        );
        let (gqa_attn_gate, attn_bgl) = compile_pipe_dyn(
            &device,
            "gqa_decode_attn_gate",
            sh.gqa_decode_attn_gate,
            &[false, false, false, false, false, true],
            32,
        );
        let (argmax_f32, argmax_bgl) =
            compile_pipe_dyn(&device, "argmax_f32", sh.argmax_f32, &[false, true], 16);

        // Per-step dynamic uniform slots: 0=wte_ind, 1=argmax, 2+2*i=rope[i], 2+2*i+1=attn[i]
        let slots_per_step = 2 + 2 * cfg.n_layer;
        let step_uniform_stride = slots_per_step * UNIFORM_STRIDE;
        let dyn_uniform_cpu = vec![0_u8; MAX_CHAIN * step_uniform_stride];
        let dyn_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dyn_uniforms"),
            size: dyn_uniform_cpu.len() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let (_, wte_q_off) = manifest.u32_offset("wte.quants")?;
        let (_, wte_s_off) = manifest.u32_offset("wte.scales")?;

        let dyn_slice = |slot: usize, byte_size: u64| {
            wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &dyn_uniform_buf,
                offset: (slot * UNIFORM_STRIDE) as u64,
                size: std::num::NonZeroU64::new(byte_size),
            })
        };

        let wte_ind_bg = make_bg(
            &device,
            "wte_ind_bg",
            &wte_ind_bgl,
            &[
                shard_bufs[0].as_entire_binding(),
                tok_buf.as_entire_binding(),
                x_buf.as_entire_binding(),
                x0_buf.as_entire_binding(),
                dyn_slice(0, 16),
            ],
        );

        let argmax_bg = make_bg(
            &device,
            "argmax_bg",
            &argmax_bgl,
            &[
                logits_buf.as_entire_binding(),
                tok_buf.as_entire_binding(),
                dyn_slice(1, 16),
            ],
        );

        let rms_u = u32_uniform(&device, "rms_u", &[d as u32, 0, 0, cfg.rms_eps.to_bits()]);
        let rms_bg = make_bg(
            &device,
            "rms_bg",
            &rms_bgl,
            &[
                x_buf.as_entire_binding(),
                h_buf.as_entire_binding(),
                rms_u.as_entire_binding(),
            ],
        );

        let lm_u = u32_uniform(
            &device,
            "lm_head_u",
            &[cfg.vocab_size as u32, d as u32, wte_q_off, wte_s_off],
        );
        let lm_head_bg = make_bg(
            &device,
            "lm_head_bg",
            &q8_bgl,
            &[
                shard_bufs[0].as_entire_binding(),
                h_buf.as_entire_binding(),
                logits_buf.as_entire_binding(),
                lm_u.as_entire_binding(),
            ],
        );

        let mut layers = Vec::with_capacity(cfg.n_layer);
        for i in 0..cfg.n_layer {
            let x0_skip_bg = if i > 0 && cfg.use_x0_skip {
                let lam_r = manifest.f32_scalar(raw_shards, &format!("blocks.{i}.x0_lambda_r"))?;
                let lam_0 = manifest.f32_scalar(raw_shards, &format!("blocks.{i}.x0_lambda_0"))?;
                let u = u32_uniform(
                    &device,
                    &format!("x0_u_{i}"),
                    &[d as u32, 0, lam_r.to_bits(), lam_0.to_bits()],
                );
                Some(make_bg(
                    &device,
                    &format!("x0_bg_{i}"),
                    &x0_bgl,
                    &[
                        x_buf.as_entire_binding(),
                        x0_buf.as_entire_binding(),
                        u.as_entire_binding(),
                    ],
                ))
            } else {
                None
            };

            let (s_idx, ca_q) =
                manifest.u32_offset(&format!("blocks.{i}.attn.c_attn.weight.quants"))?;
            let (_, ca_s) =
                manifest.u32_offset(&format!("blocks.{i}.attn.c_attn.weight.scales"))?;
            let ca_u = u32_uniform(
                &device,
                &format!("ca_u_{i}"),
                &[
                    (d + 2 * kv_dim) as u32,
                    d as u32,
                    ca_q,
                    ca_s,
                    0,
                    0,
                    0,
                    1.0_f32.to_bits(),
                ],
            );
            let c_attn_bg = make_bg(
                &device,
                &format!("ca_bg_{i}"),
                &q4f_bgl,
                &[
                    shard_bufs[s_idx].as_entire_binding(),
                    h_buf.as_entire_binding(),
                    qkv_buf.as_entire_binding(),
                    ca_u.as_entire_binding(),
                ],
            );

            let rope_slot = 2 + 2 * i;
            let attn_slot = 2 + 2 * i + 1;
            let v_lam_f32_off = if i > 0 && cfg.use_value_residual {
                manifest
                    .u32_offset(&format!("blocks.{i}.attn.v_lambda_logit"))?
                    .1
            } else {
                0
            };
            let (_, gate_f32_off) =
                manifest.u32_offset(&format!("blocks.{i}.attn.c_gate.weight"))?;

            let rope_bg = make_bg(
                &device,
                &format!("rope_bg_{i}"),
                &rope_bgl,
                &[
                    qkv_buf.as_entire_binding(),
                    v0_buf.as_entire_binding(),
                    k_cache.as_entire_binding(),
                    v_cache.as_entire_binding(),
                    shard_bufs[0].as_entire_binding(),
                    dyn_slice(rope_slot, 32),
                ],
            );

            let attn_bg = make_bg(
                &device,
                &format!("attn_bg_{i}"),
                &attn_bgl,
                &[
                    qkv_buf.as_entire_binding(),
                    k_cache.as_entire_binding(),
                    v_cache.as_entire_binding(),
                    h_buf.as_entire_binding(),
                    shard_bufs[0].as_entire_binding(),
                    attn_y_buf.as_entire_binding(),
                    dyn_slice(attn_slot, 32),
                ],
            );

            let (_, cp_q) =
                manifest.u32_offset(&format!("blocks.{i}.attn.c_proj.weight.quants"))?;
            let (_, cp_s) =
                manifest.u32_offset(&format!("blocks.{i}.attn.c_proj.weight.scales"))?;
            let alpha_attn = manifest.f32_scalar(raw_shards, &format!("blocks.{i}.alpha_attn"))?;
            let cp_u = u32_uniform(
                &device,
                &format!("cp_u_{i}"),
                &[
                    d as u32,
                    d as u32,
                    cp_q,
                    cp_s,
                    2,
                    0,
                    0,
                    alpha_attn.to_bits(),
                ],
            );
            let c_proj_add_bg = make_bg(
                &device,
                &format!("cp_add_bg_{i}"),
                &q4f_bgl,
                &[
                    shard_bufs[s_idx].as_entire_binding(),
                    attn_y_buf.as_entire_binding(),
                    x_buf.as_entire_binding(),
                    cp_u.as_entire_binding(),
                ],
            );

            let (_, fc_q) = manifest.u32_offset(&format!("blocks.{i}.mlp.c_fc.weight.quants"))?;
            let (_, fc_s) = manifest.u32_offset(&format!("blocks.{i}.mlp.c_fc.weight.scales"))?;
            let fc_u = u32_uniform(
                &device,
                &format!("fc_u_{i}"),
                &[
                    cfg.mlp_hidden as u32,
                    d as u32,
                    fc_q,
                    fc_s,
                    1,
                    0,
                    0,
                    1.0_f32.to_bits(),
                ],
            );
            let c_fc_relu2_bg = make_bg(
                &device,
                &format!("fc_r2_bg_{i}"),
                &q4f_bgl,
                &[
                    shard_bufs[s_idx].as_entire_binding(),
                    h_buf.as_entire_binding(),
                    mlp_h_buf.as_entire_binding(),
                    fc_u.as_entire_binding(),
                ],
            );

            let (_, mp_q) = manifest.u32_offset(&format!("blocks.{i}.mlp.c_proj.weight.quants"))?;
            let (_, mp_s) = manifest.u32_offset(&format!("blocks.{i}.mlp.c_proj.weight.scales"))?;
            let alpha_mlp = manifest.f32_scalar(raw_shards, &format!("blocks.{i}.alpha_mlp"))?;
            let mp_u = u32_uniform(
                &device,
                &format!("mp_u_{i}"),
                &[
                    d as u32,
                    cfg.mlp_hidden as u32,
                    mp_q,
                    mp_s,
                    2,
                    0,
                    0,
                    alpha_mlp.to_bits(),
                ],
            );
            let mlp_proj_add_bg = make_bg(
                &device,
                &format!("mp_add_bg_{i}"),
                &q4f_bgl,
                &[
                    shard_bufs[s_idx].as_entire_binding(),
                    mlp_h_buf.as_entire_binding(),
                    x_buf.as_entire_binding(),
                    mp_u.as_entire_binding(),
                ],
            );

            layers.push(LayerBindGroups {
                x0_skip_bg,
                c_attn_bg,
                rope_bg,
                attn_bg,
                c_proj_add_bg,
                c_fc_relu2_bg,
                mlp_proj_add_bg,
                rope_u_off: rope_slot * UNIFORM_STRIDE,
                attn_u_off: attn_slot * UNIFORM_STRIDE,
                v_lam_f32_off,
                gate_f32_off,
            });
        }

        Ok(Self {
            adapter_name,
            manifest,
            max_seq,
            device,
            queue,
            pipes: Pipelines {
                wte_lookup_ind,
                x0_skip,
                rmsnorm,
                q4_matvec_fused,
                q8_matvec,
                rope_qknorm_vres_kv,
                gqa_attn_gate,
                argmax_f32,
            },
            wte_ind_bg,
            rms_bg,
            lm_head_bg,
            argmax_bg,
            layers,
            step_uniform_stride,
            dyn_uniform_buf,
            dyn_uniform_cpu,
            logits_buf,
            staging_buf,
            tok_buf,
            tok_staging,
            wte_q_off,
            wte_s_off,
            pos: 0,
            firefox_kick: false,
        })
    }

    pub fn reset(&mut self) {
        self.pos = 0;
    }

    pub fn pos(&self) -> usize {
        self.pos
    }

    pub fn rewind_pos(&mut self, n: usize) {
        self.pos = self.pos.saturating_sub(n);
    }

    /// Truncates the KV cache cursor to `new_pos` (<= current `pos`) for prefix KV cache reuse.
    pub fn truncate_pos(&mut self, new_pos: usize) {
        if new_pos < self.pos {
            self.pos = new_pos;
        }
    }

    fn fill_step_uniforms(
        &mut self,
        step_idx: usize,
        pos: u32,
        tok_slot: u32,
        argmax_out_slot: u32,
    ) {
        let cfg = &self.manifest.config;
        let d = cfg.n_embd as u32;
        let hd = (cfg.n_embd / cfg.n_head) as u32;
        let base = step_idx * self.step_uniform_stride;

        let wte_params: [u32; 4] = [tok_slot, d, self.wte_q_off, self.wte_s_off];
        self.dyn_uniform_cpu[base..base + 16].copy_from_slice(bytemuck::cast_slice(&wte_params));

        let arg_params: [u32; 4] = [cfg.vocab_size as u32, argmax_out_slot, 0, 0];
        self.dyn_uniform_cpu[base + UNIFORM_STRIDE..base + UNIFORM_STRIDE + 16]
            .copy_from_slice(bytemuck::cast_slice(&arg_params));

        for (i, lyr) in self.layers.iter().enumerate() {
            let rope_p: [u32; 8] = [
                pos,
                i as u32,
                self.max_seq as u32,
                cfg.n_head as u32,
                cfg.n_kv_head as u32,
                hd,
                lyr.v_lam_f32_off,
                cfg.rope_base.to_bits(),
            ];
            let r_off = base + lyr.rope_u_off;
            self.dyn_uniform_cpu[r_off..r_off + 32].copy_from_slice(bytemuck::cast_slice(&rope_p));

            let attn_p: [u32; 8] = [
                pos,
                i as u32,
                self.max_seq as u32,
                cfg.n_head as u32,
                cfg.n_kv_head as u32,
                hd,
                d,
                lyr.gate_f32_off,
            ];
            let a_off = base + lyr.attn_u_off;
            self.dyn_uniform_cpu[a_off..a_off + 32].copy_from_slice(bytemuck::cast_slice(&attn_p));
        }
    }

    fn record_step_dispatches<'a>(
        &'a self,
        pass: &mut wgpu::ComputePass<'a>,
        step_idx: usize,
        run_lm_head: bool,
        run_argmax: bool,
    ) {
        let cfg = &self.manifest.config;
        let d = cfg.n_embd as u32;
        let hd = (cfg.n_embd / cfg.n_head) as u32;
        let kv_dim = (cfg.n_kv_head as u32) * hd;
        let qkv_m = d + 2 * kv_dim;
        let mlp_m = cfg.mlp_hidden as u32;
        let dyn_off = (step_idx * self.step_uniform_stride) as u32;

        pass.set_pipeline(&self.pipes.wte_lookup_ind);
        pass.set_bind_group(0, &self.wte_ind_bg, &[dyn_off]);
        pass.dispatch_workgroups(d.div_ceil(64), 1, 1);

        for lyr in &self.layers {
            if let Some(ref x0_bg) = lyr.x0_skip_bg {
                pass.set_pipeline(&self.pipes.x0_skip);
                pass.set_bind_group(0, x0_bg, &[]);
                pass.dispatch_workgroups(d.div_ceil(64), 1, 1);
            }

            pass.set_pipeline(&self.pipes.rmsnorm);
            pass.set_bind_group(0, &self.rms_bg, &[]);
            pass.dispatch_workgroups(1, 1, 1);

            pass.set_pipeline(&self.pipes.q4_matvec_fused);
            pass.set_bind_group(0, &lyr.c_attn_bg, &[]);
            pass.dispatch_workgroups(qkv_m.div_ceil(4), 1, 1);

            pass.set_pipeline(&self.pipes.rope_qknorm_vres_kv);
            pass.set_bind_group(0, &lyr.rope_bg, &[dyn_off]);
            pass.dispatch_workgroups((cfg.n_head + cfg.n_kv_head) as u32, 1, 1);

            pass.set_pipeline(&self.pipes.gqa_attn_gate);
            pass.set_bind_group(0, &lyr.attn_bg, &[dyn_off]);
            pass.dispatch_workgroups(cfg.n_head as u32, 1, 1);

            pass.set_pipeline(&self.pipes.q4_matvec_fused);
            pass.set_bind_group(0, &lyr.c_proj_add_bg, &[]);
            pass.dispatch_workgroups(d.div_ceil(4), 1, 1);

            pass.set_pipeline(&self.pipes.rmsnorm);
            pass.set_bind_group(0, &self.rms_bg, &[]);
            pass.dispatch_workgroups(1, 1, 1);

            pass.set_pipeline(&self.pipes.q4_matvec_fused);
            pass.set_bind_group(0, &lyr.c_fc_relu2_bg, &[]);
            pass.dispatch_workgroups(mlp_m.div_ceil(4), 1, 1);

            pass.set_pipeline(&self.pipes.q4_matvec_fused);
            pass.set_bind_group(0, &lyr.mlp_proj_add_bg, &[]);
            pass.dispatch_workgroups(d.div_ceil(4), 1, 1);
        }

        if run_lm_head {
            pass.set_pipeline(&self.pipes.rmsnorm);
            pass.set_bind_group(0, &self.rms_bg, &[]);
            pass.dispatch_workgroups(1, 1, 1);

            pass.set_pipeline(&self.pipes.q8_matvec);
            pass.set_bind_group(0, &self.lm_head_bg, &[]);
            pass.dispatch_workgroups((cfg.vocab_size as u32).div_ceil(4), 1, 1);

            if run_argmax {
                pass.set_pipeline(&self.pipes.argmax_f32);
                pass.set_bind_group(0, &self.argmax_bg, &[dyn_off]);
                pass.dispatch_workgroups(1, 1, 1);
            }
        }
    }

    /// Prefills up to `MAX_CHAIN` prompt tokens in a single `CommandEncoder` submission!
    pub fn prefill_batch(&mut self, tok_ids: &[u32]) -> Result<(), String> {
        if tok_ids.is_empty() {
            return Ok(());
        }
        for chunk in tok_ids.chunks(MAX_CHAIN) {
            if self.pos + chunk.len() > self.max_seq {
                return Err(format!("sequence length limit ({}) reached", self.max_seq));
            }
            self.queue
                .write_buffer(&self.tok_buf, 0, bytemuck::cast_slice(chunk));
            let base_pos = self.pos as u32;
            for (s, _) in chunk.iter().enumerate() {
                self.fill_step_uniforms(s, base_pos + s as u32, s as u32, 0);
            }
            self.queue.write_buffer(
                &self.dyn_uniform_buf,
                0,
                &self.dyn_uniform_cpu[..chunk.len() * self.step_uniform_stride],
            );
            let mut enc = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("laminar_prefill_batch"),
                });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("laminar_prefill"),
                    timestamp_writes: None,
                });
                for s in 0..chunk.len() {
                    self.record_step_dispatches(&mut pass, s, false, false);
                }
            }
            self.queue.submit(Some(enc.finish()));
            self.pos += chunk.len();
        }
        Ok(())
    }

    /// Runs one token through all 24 layers and returns full logits (or empty Vec for prefill).
    pub async fn forward(&mut self, tok_id: u32, compute_logits: bool) -> Result<Vec<f32>, String> {
        if self.pos >= self.max_seq {
            return Err(format!("sequence length limit ({}) reached", self.max_seq));
        }
        let vocab_bytes = (self.manifest.config.vocab_size * 4) as u64;
        self.queue
            .write_buffer(&self.tok_buf, 0, bytemuck::bytes_of(&tok_id));
        self.fill_step_uniforms(0, self.pos as u32, 0, 1);
        self.queue.write_buffer(
            &self.dyn_uniform_buf,
            0,
            &self.dyn_uniform_cpu[..self.step_uniform_stride],
        );

        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("laminar_step"),
            });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("laminar_24L"),
                timestamp_writes: None,
            });
            self.record_step_dispatches(&mut pass, 0, compute_logits, false);
        }
        if compute_logits {
            enc.copy_buffer_to_buffer(&self.logits_buf, 0, &self.staging_buf, 0, vocab_bytes);
        }
        self.queue.submit(Some(enc.finish()));
        self.pos += 1;

        if !compute_logits {
            return Ok(Vec::new());
        }

        let slice = self.staging_buf.slice(..);
        let (tx, rx) = futures_channel::oneshot::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        #[cfg(not(target_arch = "wasm32"))]
        self.device.poll(wgpu::Maintain::Wait);
        rx.await
            .map_err(|_| "wgpu readback channel dropped".to_owned())?
            .map_err(|e| format!("wgpu map_async error: {e:?}"))?;

        let mapped = slice.get_mapped_range();
        let logits: Vec<f32> = bytemuck::cast_slice(&mapped).to_vec();
        drop(mapped);
        self.staging_buf.unmap();
        Ok(logits)
    }

    #[cfg(target_arch = "wasm32")]
    async fn await_map_with_optional_kick(
        &self,
        mut rx: futures_channel::oneshot::Receiver<Result<(), wgpu::BufferAsyncError>>,
    ) -> Result<(), String> {
        if !self.firefox_kick {
            return rx
                .await
                .map_err(|_| "wgpu readback channel dropped".to_owned())?
                .map_err(|e| format!("wgpu map_async error: {e:?}"));
        }
        // Firefox Bug 1870699 workaround: empty `queue.submit([])` triggers `WebGPUParent::RecvQueueSubmit`
        // to poll `wgpu-core` immediately instead of waiting for the hardcoded 100ms `POLL_TIME_MS` timer!
        let mut delay_ms = 1i32;
        loop {
            match rx.try_recv() {
                Ok(Some(res)) => return res.map_err(|e| format!("wgpu map_async error: {e:?}")),
                Ok(None) => {
                    self.queue.submit(std::iter::empty());
                    let promise = js_sys::Promise::new(&mut |resolve, _| {
                        if let Some(win) = web_sys::window() {
                            let _ = win.set_timeout_with_callback_and_timeout_and_arguments_0(
                                &resolve, delay_ms,
                            );
                        } else {
                            let _ = resolve.call0(&wasm_bindgen::JsValue::NULL);
                        }
                    });
                    let _ = wasm_bindgen_futures::JsFuture::from(promise).await;
                    delay_ms = (delay_ms * 2).min(4);
                }
                Err(_) => return Err("wgpu readback channel dropped".to_owned()),
            }
        }
    }

    async fn readback_u32s(&self, count: usize) -> Result<Vec<u32>, String> {
        let byte_len = (count * 4) as u64;
        let slice = self.tok_staging.slice(0..byte_len);
        let (tx, rx) = futures_channel::oneshot::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.device.poll(wgpu::Maintain::Wait);
            rx.await
                .map_err(|_| "wgpu readback channel dropped".to_owned())?
                .map_err(|e| format!("wgpu map_async error: {e:?}"))?;
        }
        #[cfg(target_arch = "wasm32")]
        self.await_map_with_optional_kick(rx).await?;
        let mapped = slice.get_mapped_range();
        let vals: Vec<u32> = bytemuck::cast_slice(&mapped).to_vec();
        drop(mapped);
        self.tok_staging.unmap();
        Ok(vals)
    }

    /// Ultra-low-overhead single greedy decode step (4-byte GPU argmax readback).
    pub async fn forward_greedy(&mut self, tok_id: u32) -> Result<u32, String> {
        let v = self.forward_greedy_chunk(tok_id, 1).await?;
        Ok(v[0])
    }

    /// GPU-chained multi-token greedy decode: chains `n_steps` (`1..=MAX_CHAIN`) consecutive tokens
    /// entirely on the GPU in ONE `CommandEncoder` + ONE `mapAsync` readback!
    /// Bypasses Firefox's 100ms `POLL_TIME_MS` timer (16x speedup) and slashes IPC on Chrome/Metal.
    pub async fn forward_greedy_chunk(
        &mut self,
        first_tok: u32,
        n_steps: usize,
    ) -> Result<Vec<u32>, String> {
        let avail = self.max_seq.saturating_sub(self.pos);
        if avail == 0 {
            return Err(format!("sequence length limit ({}) reached", self.max_seq));
        }
        let n = n_steps.clamp(1, MAX_CHAIN.min(avail));

        self.queue
            .write_buffer(&self.tok_buf, 0, bytemuck::bytes_of(&first_tok));
        let base_pos = self.pos as u32;
        for s in 0..n {
            // Step `s` reads `tok_buf[s]` and writes winning token to `tok_buf[s + 1]`
            self.fill_step_uniforms(s, base_pos + s as u32, s as u32, (s + 1) as u32);
        }
        self.queue.write_buffer(
            &self.dyn_uniform_buf,
            0,
            &self.dyn_uniform_cpu[..n * self.step_uniform_stride],
        );

        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("laminar_greedy_chunk"),
            });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("laminar_chain"),
                timestamp_writes: None,
            });
            for s in 0..n {
                self.record_step_dispatches(&mut pass, s, true, true);
            }
        }
        enc.copy_buffer_to_buffer(&self.tok_buf, 4, &self.tok_staging, 0, (n * 4) as u64);
        self.queue.submit(Some(enc.finish()));
        self.pos += n;

        self.readback_u32s(n).await
    }

    /// Runs a quick 4-part latency diagnostic (empty sync, 1-step greedy, 16-step GPU-chained).
    pub async fn bench_breakdown(&mut self, now_ms: fn() -> f64) -> Result<(f64, String), String> {
        let saved_pos = self.pos;
        let reps = 3usize;

        // 1. Empty copy + 4B mapAsync (detects Firefox's 100ms POLL_TIME_MS vs Chrome's ~1ms!)
        self.firefox_kick = false;
        let mut empty_ms = 0.0;
        for r in 0..=reps {
            let t0 = now_ms();
            let mut enc = self.device.create_command_encoder(&Default::default());
            enc.copy_buffer_to_buffer(&self.tok_buf, 0, &self.tok_staging, 0, 4);
            self.queue.submit(Some(enc.finish()));
            let _ = self.readback_u32s(1).await?;
            if r > 0 {
                empty_ms += now_ms() - t0;
            }
        }
        empty_ms /= reps as f64;

        // 1b. If slow timer detected (e.g. Firefox 100ms poll), test empty `queue.submit([])` kick!
        #[cfg_attr(not(target_arch = "wasm32"), allow(unused_mut))]
        let mut eff_sync_ms = empty_ms;
        #[cfg_attr(not(target_arch = "wasm32"), allow(unused_mut))]
        let mut kick_note = String::new();
        #[cfg(target_arch = "wasm32")]
        if empty_ms > 20.0 {
            self.firefox_kick = true;
            let mut kick_ms = 0.0;
            for r in 0..=reps {
                let t0 = now_ms();
                let mut enc = self.device.create_command_encoder(&Default::default());
                enc.copy_buffer_to_buffer(&self.tok_buf, 0, &self.tok_staging, 0, 4);
                self.queue.submit(Some(enc.finish()));
                let _ = self.readback_u32s(1).await?;
                if r > 0 {
                    kick_ms += now_ms() - t0;
                }
            }
            kick_ms /= reps as f64;
            if kick_ms < empty_ms * 0.5 {
                eff_sync_ms = kick_ms;
                kick_note = format!(" | kick={kick_ms:.1}ms(ON)");
            } else {
                self.firefox_kick = false;
                kick_note = format!(" | kick={kick_ms:.1}ms(OFF)");
            }
        }

        // 2. Single greedy step
        let mut step1_ms = 0.0;
        for r in 0..=reps {
            self.pos = 0;
            let t0 = now_ms();
            let _ = self.forward_greedy_chunk(0, 1).await?;
            if r > 0 {
                step1_ms += now_ms() - t0;
            }
        }
        step1_ms /= reps as f64;

        // 3. 16-token GPU-chained greedy chunk (1 mapAsync for 16 tokens!)
        self.pos = 0;
        let _ = self.forward_greedy_chunk(0, MAX_CHAIN).await?;
        self.pos = 0;
        let t0 = now_ms();
        let _ = self.forward_greedy_chunk(0, MAX_CHAIN).await?;
        let chain16_total = now_ms() - t0;
        let chain16_tps = (MAX_CHAIN as f64) / (chain16_total / 1000.0).max(1e-4);

        self.pos = saved_pos;
        let msg = format!(
            "empty_sync={empty_ms:.1}ms{kick_note} | step1={step1_ms:.1}ms | chain16={chain16_total:.1}ms ({chain16_tps:.1} tok/s)"
        );
        Ok((eff_sync_ms, msg))
    }
}
