//! WebGL2 (`#version 300 es`) texture-packed fragment-compute backend powered by Laminar's
//! `laminar_core::dsl::lower_webgl::emit_webgl2_llm_shaders()`.
//!
//! Used automatically on browsers without WebGPU (requires WebGL2 + `EXT_color_buffer_float`).

#![cfg(target_arch = "wasm32")]

use wasm_bindgen::JsCast;
use web_sys::{
    HtmlCanvasElement, WebGl2RenderingContext as Gl, WebGlFramebuffer, WebGlProgram, WebGlShader,
    WebGlTexture, WebGlUniformLocation,
};

use crate::{
    cpu_backend::{f16_bits_to_f32, q8_0_matvec_cpu, rms_norm_slice},
    manifest::Manifest,
};

struct Q4Tex {
    quants_tex: WebGlTexture,
    scales_tex: WebGlTexture,
    m: i32,
    k: i32,
}

struct WebGlLayer {
    c_attn: Q4Tex,
    c_proj: Q4Tex,
    c_fc: Q4Tex,
    mlp_proj: Q4Tex,
    c_gate: Vec<f32>,
    alpha_attn: f32,
    alpha_mlp: f32,
    v_lam: Vec<f32>,
    x0_lam_r: f32,
    x0_lam_0: f32,
}

pub struct WebGl2Backend {
    pub adapter_name: String,
    gl: Gl,
    prog_q4: WebGlProgram,
    loc_quants: WebGlUniformLocation,
    loc_scales: WebGlUniformLocation,
    loc_x: WebGlUniformLocation,
    loc_m: WebGlUniformLocation,
    loc_k: WebGlUniformLocation,
    x_tex: WebGlTexture,
    #[allow(dead_code)]
    out_tex: WebGlTexture,
    fbo: WebGlFramebuffer,
    manifest: Manifest,
    shard0_u32: Vec<u32>,
    wte_q: usize,
    wte_s: usize,
    layers: Vec<WebGlLayer>,
    max_seq: usize,
    k_cache: Vec<f32>,
    v_cache: Vec<f32>,
    x: Vec<f32>,
    x0: Vec<f32>,
    h: Vec<f32>,
    qkv: Vec<f32>,
    v0: Vec<f32>,
    attn_y: Vec<f32>,
    attn_out: Vec<f32>,
    mlp_h: Vec<f32>,
    mlp_out: Vec<f32>,
    logits: Vec<f32>,
    pos: usize,
}

fn compile_shader(gl: &Gl, kind: u32, src: &str) -> Result<WebGlShader, String> {
    let sh = gl
        .create_shader(kind)
        .ok_or_else(|| "failed to create WebGL2 shader".to_owned())?;
    gl.shader_source(&sh, src);
    gl.compile_shader(&sh);
    if gl
        .get_shader_parameter(&sh, Gl::COMPILE_STATUS)
        .as_bool()
        .unwrap_or(false)
    {
        Ok(sh)
    } else {
        let log = gl.get_shader_info_log(&sh).unwrap_or_default();
        Err(format!("WebGL2 shader compile error: {log}"))
    }
}

fn link_program(gl: &Gl, vs_src: &str, fs_src: &str) -> Result<WebGlProgram, String> {
    let vs = compile_shader(gl, Gl::VERTEX_SHADER, vs_src)?;
    let fs = compile_shader(gl, Gl::FRAGMENT_SHADER, fs_src)?;
    let prog = gl
        .create_program()
        .ok_or_else(|| "failed to create WebGL2 program".to_owned())?;
    gl.attach_shader(&prog, &vs);
    gl.attach_shader(&prog, &fs);
    gl.link_program(&prog);
    if gl
        .get_program_parameter(&prog, Gl::LINK_STATUS)
        .as_bool()
        .unwrap_or(false)
    {
        Ok(prog)
    } else {
        let log = gl.get_program_info_log(&prog).unwrap_or_default();
        Err(format!("WebGL2 link error: {log}"))
    }
}

fn setup_nearest_tex(gl: &Gl, tex: &WebGlTexture) {
    gl.bind_texture(Gl::TEXTURE_2D, Some(tex));
    gl.tex_parameteri(Gl::TEXTURE_2D, Gl::TEXTURE_MIN_FILTER, Gl::NEAREST as i32);
    gl.tex_parameteri(Gl::TEXTURE_2D, Gl::TEXTURE_MAG_FILTER, Gl::NEAREST as i32);
    gl.tex_parameteri(Gl::TEXTURE_2D, Gl::TEXTURE_WRAP_S, Gl::CLAMP_TO_EDGE as i32);
    gl.tex_parameteri(Gl::TEXTURE_2D, Gl::TEXTURE_WRAP_T, Gl::CLAMP_TO_EDGE as i32);
}

fn upload_u32_tex(
    gl: &Gl,
    internal_fmt: i32,
    fmt: u32,
    w: i32,
    h: i32,
    data: &[u32],
) -> Result<WebGlTexture, String> {
    let tex = gl
        .create_texture()
        .ok_or_else(|| "create_texture failed".to_owned())?;
    setup_nearest_tex(gl, &tex);
    gl.pixel_storei(Gl::UNPACK_ALIGNMENT, 4);
    let view = unsafe { js_sys::Uint32Array::view(data) };
    gl.tex_image_2d_with_i32_and_i32_and_i32_and_format_and_type_and_opt_array_buffer_view(
        Gl::TEXTURE_2D,
        0,
        internal_fmt,
        w,
        h,
        0,
        fmt,
        Gl::UNSIGNED_INT,
        Some(&view),
    )
    .map_err(|e| format!("tex_image_2d u32 failed: {e:?}"))?;
    Ok(tex)
}

fn upload_q4_tex(
    gl: &Gl,
    manifest: &Manifest,
    shards: &[Vec<u8>],
    base_name: &str,
    m: usize,
    k: usize,
) -> Result<Q4Tex, String> {
    let qt = manifest.tensor(&format!("{base_name}.quants"))?;
    let st = manifest.tensor(&format!("{base_name}.scales"))?;
    let q_u32: &[u32] =
        bytemuck::cast_slice(&shards[qt.shard][qt.byte_offset..qt.byte_offset + qt.byte_length]);
    let s_u32: &[u32] =
        bytemuck::cast_slice(&shards[st.shard][st.byte_offset..st.byte_offset + st.byte_length]);
    // RGBA32UI: 4 u32 per texel = 32 Q4_0 weights -> width = K/32, height = M
    let quants_tex = upload_u32_tex(
        gl,
        Gl::RGBA32UI as i32,
        Gl::RGBA_INTEGER,
        (k / 32) as i32,
        m as i32,
        q_u32,
    )?;
    let scales_tex = upload_u32_tex(
        gl,
        Gl::R32UI as i32,
        Gl::RED_INTEGER,
        (k / 64) as i32,
        m as i32,
        s_u32,
    )?;
    Ok(Q4Tex {
        quants_tex,
        scales_tex,
        m: m as i32,
        k: k as i32,
    })
}

impl WebGl2Backend {
    pub fn new(manifest: Manifest, raw_shards: &[Vec<u8>], max_seq: usize) -> Result<Self, String> {
        let win = web_sys::window().ok_or_else(|| "no window".to_owned())?;
        let doc = win.document().ok_or_else(|| "no document".to_owned())?;
        let canvas: HtmlCanvasElement = doc
            .create_element("canvas")
            .map_err(|e| format!("{e:?}"))?
            .dyn_into()
            .map_err(|_| "canvas cast failed".to_owned())?;
        let cfg = &manifest.config;
        let max_out = cfg
            .mlp_hidden
            .max(cfg.n_embd + 2 * cfg.n_kv_head * (cfg.n_embd / cfg.n_head));
        canvas.set_width(max_out as u32);
        canvas.set_height(1);

        let gl: Gl = canvas
            .get_context("webgl2")
            .map_err(|e| format!("{e:?}"))?
            .ok_or_else(|| "WebGL2 context unavailable".to_owned())?
            .dyn_into()
            .map_err(|_| "WebGL2 cast failed".to_owned())?;

        if gl
            .get_extension("EXT_color_buffer_float")
            .ok()
            .flatten()
            .is_none()
        {
            return Err("WebGL2 EXT_color_buffer_float extension unavailable".to_owned());
        }

        let renderer = gl
            .get_parameter(Gl::RENDERER)
            .ok()
            .and_then(|v| v.as_string())
            .unwrap_or_else(|| "WebGL2".to_owned());
        let adapter_name = format!("{renderer} (WebGL2 · Laminar GLSL ES 3.00)");

        let sh = laminar_core::dsl::lower_webgl::emit_webgl2_llm_shaders();
        let prog_q4 = link_program(&gl, sh.fullscreen_vs, sh.q4_0_matvec_fs)?;
        let loc_quants = gl
            .get_uniform_location(&prog_q4, "u_quants")
            .ok_or_else(|| "missing u_quants".to_owned())?;
        let loc_scales = gl
            .get_uniform_location(&prog_q4, "u_scales")
            .ok_or_else(|| "missing u_scales".to_owned())?;
        let loc_x = gl
            .get_uniform_location(&prog_q4, "u_x")
            .ok_or_else(|| "missing u_x".to_owned())?;
        let loc_m = gl
            .get_uniform_location(&prog_q4, "u_m")
            .ok_or_else(|| "missing u_m".to_owned())?;
        let loc_k = gl
            .get_uniform_location(&prog_q4, "u_k")
            .ok_or_else(|| "missing u_k".to_owned())?;

        let x_tex = gl
            .create_texture()
            .ok_or_else(|| "x_tex failed".to_owned())?;
        setup_nearest_tex(&gl, &x_tex);

        let out_tex = gl
            .create_texture()
            .ok_or_else(|| "out_tex failed".to_owned())?;
        setup_nearest_tex(&gl, &out_tex);
        gl.tex_image_2d_with_i32_and_i32_and_i32_and_format_and_type_and_opt_array_buffer_view(
            Gl::TEXTURE_2D,
            0,
            Gl::R32F as i32,
            max_out as i32,
            1,
            0,
            Gl::RED,
            Gl::FLOAT,
            None,
        )
        .map_err(|e| format!("out_tex alloc failed: {e:?}"))?;

        let fbo = gl
            .create_framebuffer()
            .ok_or_else(|| "fbo failed".to_owned())?;
        gl.bind_framebuffer(Gl::FRAMEBUFFER, Some(&fbo));
        gl.framebuffer_texture_2d(
            Gl::FRAMEBUFFER,
            Gl::COLOR_ATTACHMENT0,
            Gl::TEXTURE_2D,
            Some(&out_tex),
            0,
        );

        let d = cfg.n_embd;
        let hd = d / cfg.n_head;
        let kv_dim = cfg.n_kv_head * hd;
        let max_seq = max_seq.min(cfg.seq_len);

        let mut layers = Vec::with_capacity(cfg.n_layer);
        for i in 0..cfg.n_layer {
            let c_attn = upload_q4_tex(
                &gl,
                &manifest,
                raw_shards,
                &format!("blocks.{i}.attn.c_attn.weight"),
                d + 2 * kv_dim,
                d,
            )?;
            let c_proj = upload_q4_tex(
                &gl,
                &manifest,
                raw_shards,
                &format!("blocks.{i}.attn.c_proj.weight"),
                d,
                d,
            )?;
            let c_fc = upload_q4_tex(
                &gl,
                &manifest,
                raw_shards,
                &format!("blocks.{i}.mlp.c_fc.weight"),
                cfg.mlp_hidden,
                d,
            )?;
            let mlp_proj = upload_q4_tex(
                &gl,
                &manifest,
                raw_shards,
                &format!("blocks.{i}.mlp.c_proj.weight"),
                d,
                cfg.mlp_hidden,
            )?;

            let c_gate = manifest
                .f32_slice(raw_shards, &format!("blocks.{i}.attn.c_gate.weight"))?
                .to_vec();
            let alpha_attn = manifest.f32_scalar(raw_shards, &format!("blocks.{i}.alpha_attn"))?;
            let alpha_mlp = manifest.f32_scalar(raw_shards, &format!("blocks.{i}.alpha_mlp"))?;
            let v_lam = if i > 0 && cfg.use_value_residual {
                manifest
                    .f32_slice(raw_shards, &format!("blocks.{i}.attn.v_lambda_logit"))?
                    .iter()
                    .map(|&v| 1.0 / (1.0 + (-v).exp()))
                    .collect()
            } else {
                vec![0.0; cfg.n_kv_head]
            };
            let (x0_lam_r, x0_lam_0) = if i > 0 && cfg.use_x0_skip {
                (
                    manifest.f32_scalar(raw_shards, &format!("blocks.{i}.x0_lambda_r"))?,
                    manifest.f32_scalar(raw_shards, &format!("blocks.{i}.x0_lambda_0"))?,
                )
            } else {
                (1.0, 0.0)
            };

            layers.push(WebGlLayer {
                c_attn,
                c_proj,
                c_fc,
                mlp_proj,
                c_gate,
                alpha_attn,
                alpha_mlp,
                v_lam,
                x0_lam_r,
                x0_lam_0,
            });
        }

        let (_, wte_q) = manifest.u32_offset("wte.quants")?;
        let (_, wte_s) = manifest.u32_offset("wte.scales")?;
        let shard0_u32 = bytemuck::cast_slice::<u8, u32>(&raw_shards[0]).to_vec();

        Ok(Self {
            adapter_name,
            gl,
            prog_q4,
            loc_quants,
            loc_scales,
            loc_x,
            loc_m,
            loc_k,
            x_tex,
            out_tex,
            fbo,
            shard0_u32,
            wte_q: wte_q as usize,
            wte_s: wte_s as usize,
            layers,
            max_seq,
            k_cache: vec![0.0; cfg.n_layer * max_seq * kv_dim],
            v_cache: vec![0.0; cfg.n_layer * max_seq * kv_dim],
            x: vec![0.0; d],
            x0: vec![0.0; d],
            h: vec![0.0; d],
            qkv: vec![0.0; d + 2 * kv_dim],
            v0: vec![0.0; kv_dim],
            attn_y: vec![0.0; d],
            attn_out: vec![0.0; d],
            mlp_h: vec![0.0; cfg.mlp_hidden],
            mlp_out: vec![0.0; d],
            logits: vec![0.0; cfg.vocab_size],
            pos: 0,
            manifest,
        })
    }

    pub fn reset(&mut self) {
        self.pos = 0;
    }

    pub fn pos(&self) -> usize {
        self.pos
    }

    pub fn truncate_pos(&mut self, new_pos: usize) {
        if new_pos < self.pos {
            self.pos = new_pos;
        }
    }

    fn run_q4_matvec(&self, tex: &Q4Tex, x: &[f32], y: &mut [f32]) -> Result<(), String> {
        let gl = &self.gl;
        gl.use_program(Some(&self.prog_q4));
        gl.bind_framebuffer(Gl::FRAMEBUFFER, Some(&self.fbo));
        gl.viewport(0, 0, tex.m, 1);

        gl.active_texture(Gl::TEXTURE0);
        gl.bind_texture(Gl::TEXTURE_2D, Some(&tex.quants_tex));
        gl.uniform1i(Some(&self.loc_quants), 0);

        gl.active_texture(Gl::TEXTURE1);
        gl.bind_texture(Gl::TEXTURE_2D, Some(&tex.scales_tex));
        gl.uniform1i(Some(&self.loc_scales), 1);

        gl.active_texture(Gl::TEXTURE2);
        gl.bind_texture(Gl::TEXTURE_2D, Some(&self.x_tex));
        let x_view = unsafe { js_sys::Float32Array::view(x) };
        gl.tex_image_2d_with_i32_and_i32_and_i32_and_format_and_type_and_opt_array_buffer_view(
            Gl::TEXTURE_2D,
            0,
            Gl::R32F as i32,
            tex.k,
            1,
            0,
            Gl::RED,
            Gl::FLOAT,
            Some(&x_view),
        )
        .map_err(|e| format!("x upload failed: {e:?}"))?;
        gl.uniform1i(Some(&self.loc_x), 2);
        gl.uniform1i(Some(&self.loc_m), tex.m);
        gl.uniform1i(Some(&self.loc_k), tex.k);

        gl.draw_arrays(Gl::TRIANGLES, 0, 3);

        // Read back R32F output row into RGBA32F staging (WebGL2 readPixels guarantees RGBA+FLOAT)
        let mut rgba = vec![0.0_f32; (tex.m as usize) * 4];
        let out_view = unsafe { js_sys::Float32Array::view(&rgba) };
        gl.read_pixels_with_opt_array_buffer_view(
            0,
            0,
            tex.m,
            1,
            Gl::RGBA,
            Gl::FLOAT,
            Some(&out_view),
        )
        .map_err(|e| format!("readPixels failed: {e:?}"))?;
        let _ = &mut rgba;
        for r in 0..(tex.m as usize) {
            y[r] = rgba[r * 4];
        }
        Ok(())
    }

    pub fn forward(&mut self, tok_id: u32, compute_logits: bool) -> Result<&[f32], String> {
        let cfg = &self.manifest.config;
        if self.pos >= self.max_seq {
            return Err(format!("sequence length limit ({}) reached", self.max_seq));
        }
        let d = cfg.n_embd;
        let hd = d / cfg.n_head;
        let half = hd / 2;
        let kv_dim = cfg.n_kv_head * hd;
        let gqa_ratio = cfg.n_head / cfg.n_kv_head;
        let pos = self.pos;

        // 1. Dequantize wte[tok_id]
        let num_g = d >> 5;
        let q_row = self.wte_q + (tok_id as usize) * (d >> 2);
        let s_row = self.wte_s + (tok_id as usize) * (d >> 6);
        for g in 0..num_g {
            let sw = self.shard0_u32[s_row + (g >> 1)];
            let sb = if (g & 1) == 0 {
                (sw & 0xFFFF) as u16
            } else {
                (sw >> 16) as u16
            };
            let sc = f16_bits_to_f32(sb);
            for w in 0..8 {
                let p = self.shard0_u32[q_row + g * 8 + w];
                let o = g * 32 + w * 4;
                for j in 0..4 {
                    let v = f32::from(((p >> (j * 8)) & 0xFF) as i8) * sc;
                    self.x[o + j] = v;
                    self.x0[o + j] = v;
                }
            }
        }

        let mut rope_cos = vec![0.0_f32; half];
        let mut rope_sin = vec![0.0_f32; half];
        for j in 0..half {
            let freq = (pos as f32) / cfg.rope_base.powf((2 * j) as f32 / (hd as f32));
            rope_cos[j] = freq.cos();
            rope_sin[j] = freq.sin();
        }

        for i in 0..cfg.n_layer {
            if i > 0 && cfg.use_x0_skip {
                let lr = self.layers[i].x0_lam_r;
                let l0 = self.layers[i].x0_lam_0;
                for j in 0..d {
                    self.x[j] = lr * self.x[j] + l0 * self.x0[j];
                }
            }
            rms_norm_slice(&self.x, &mut self.h, cfg.rms_eps);

            // WebGL2 GPU Q4_0 matvec for c_attn
            let mut qkv_tmp = std::mem::take(&mut self.qkv);
            self.run_q4_matvec(&self.layers[i].c_attn, &self.h, &mut qkv_tmp)?;
            self.qkv = qkv_tmp;

            // RoPE + QK-Norm on Q
            for h in 0..cfg.n_head {
                let qh = &mut self.qkv[h * hd..(h + 1) * hd];
                for j in 0..half {
                    let x1 = qh[j];
                    let x2 = qh[j + half];
                    qh[j] = x1 * rope_cos[j] - x2 * rope_sin[j];
                    qh[j + half] = x1 * rope_sin[j] + x2 * rope_cos[j];
                }
                let ss: f32 = qh.iter().map(|&v| v * v).sum();
                let inv = 1.0 / (ss / (hd as f32) + cfg.rms_eps).sqrt();
                for v in qh.iter_mut() {
                    *v *= inv;
                }
            }

            let layer_base = i * self.max_seq * kv_dim;
            for kvh in 0..cfg.n_kv_head {
                let k_off = d + kvh * hd;
                let kh = &mut self.qkv[k_off..k_off + hd];
                for j in 0..half {
                    let x1 = kh[j];
                    let x2 = kh[j + half];
                    kh[j] = x1 * rope_cos[j] - x2 * rope_sin[j];
                    kh[j + half] = x1 * rope_sin[j] + x2 * rope_cos[j];
                }
                let ss: f32 = kh.iter().map(|&v| v * v).sum();
                let inv = 1.0 / (ss / (hd as f32) + cfg.rms_eps).sqrt();
                for v in kh.iter_mut() {
                    *v *= inv;
                }
                let cache_off = layer_base + pos * kv_dim + kvh * hd;
                self.k_cache[cache_off..cache_off + hd]
                    .copy_from_slice(&self.qkv[k_off..k_off + hd]);

                let v_off = d + kv_dim + kvh * hd;
                if i == 0 {
                    self.v0[kvh * hd..(kvh + 1) * hd].copy_from_slice(&self.qkv[v_off..v_off + hd]);
                    self.v_cache[cache_off..cache_off + hd]
                        .copy_from_slice(&self.qkv[v_off..v_off + hd]);
                } else {
                    let lam = self.layers[i].v_lam[kvh];
                    for j in 0..hd {
                        self.v_cache[cache_off + j] =
                            (1.0 - lam) * self.qkv[v_off + j] + lam * self.v0[kvh * hd + j];
                    }
                }
            }

            let sm_scale = 1.0 / (hd as f32).sqrt();
            for h in 0..cfg.n_head {
                let kvh = h / gqa_ratio;
                let qh = &self.qkv[h * hd..(h + 1) * hd];
                let g_row = &self.layers[i].c_gate[h * d..(h + 1) * d];
                let mut g_dot = 0.0_f32;
                for j in 0..d {
                    g_dot += g_row[j] * self.h[j];
                }
                let gate = 2.0 / (1.0 + (-g_dot).exp());

                let mut m_i = f32::NEG_INFINITY;
                let mut l_i = 0.0_f32;
                let mut acc = [0.0_f32; 64];
                for t in 0..=pos {
                    let c_off = layer_base + t * kv_dim + kvh * hd;
                    let mut score = 0.0_f32;
                    for j in 0..hd {
                        score += qh[j] * self.k_cache[c_off + j];
                    }
                    score *= sm_scale;
                    let m_new = m_i.max(score);
                    let alpha = (m_i - m_new).exp();
                    let p = (score - m_new).exp();
                    l_i = l_i * alpha + p;
                    for j in 0..hd {
                        acc[j] = acc[j] * alpha + p * self.v_cache[c_off + j];
                    }
                    m_i = m_new;
                }
                let inv_l = gate / l_i;
                for j in 0..hd {
                    self.attn_y[h * hd + j] = acc[j] * inv_l;
                }
            }

            let mut ao_tmp = std::mem::take(&mut self.attn_out);
            self.run_q4_matvec(&self.layers[i].c_proj, &self.attn_y, &mut ao_tmp)?;
            self.attn_out = ao_tmp;
            let aa = self.layers[i].alpha_attn;
            for j in 0..d {
                self.x[j] += aa * self.attn_out[j];
            }

            rms_norm_slice(&self.x, &mut self.h, cfg.rms_eps);
            let mut mh_tmp = std::mem::take(&mut self.mlp_h);
            self.run_q4_matvec(&self.layers[i].c_fc, &self.h, &mut mh_tmp)?;
            for v in &mut mh_tmp {
                let r = v.max(0.0);
                *v = r * r;
            }
            self.mlp_h = mh_tmp;

            let mut mo_tmp = std::mem::take(&mut self.mlp_out);
            self.run_q4_matvec(&self.layers[i].mlp_proj, &self.mlp_h, &mut mo_tmp)?;
            self.mlp_out = mo_tmp;
            let am = self.layers[i].alpha_mlp;
            for j in 0..d {
                self.x[j] += am * self.mlp_out[j];
            }
        }

        self.pos += 1;
        if compute_logits {
            rms_norm_slice(&self.x, &mut self.h, cfg.rms_eps);
            q8_0_matvec_cpu(
                &self.shard0_u32,
                self.wte_q,
                self.wte_s,
                cfg.vocab_size,
                d,
                &self.h,
                &mut self.logits,
            );
        }
        Ok(&self.logits)
    }
}
