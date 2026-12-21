//! Portable pure-Rust CPU inference backend for Laminar Q4_0 / Q8_0 sharded checkpoints.
//!
//! Serves both as the zero-dependency WASM fallback (when neither WebGPU nor WebGL2 is
//! available) and as an exact numerical reference for GPU parity tests.

use crate::manifest::Manifest;

pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from((bits >> 15) & 1);
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x3FF);
    let f = if exp == 0 {
        (mant as f32) * 2.0_f32.powi(-24)
    } else if exp == 31 {
        if mant == 0 { f32::INFINITY } else { f32::NAN }
    } else {
        (1.0 + (mant as f32) * 2.0_f32.powi(-10)) * 2.0_f32.powi((exp as i32) - 15)
    };
    if sign != 0 { -f } else { f }
}

pub fn q4_0_matvec_cpu(
    shard: &[u32],
    q_u32_off: usize,
    s_u32_off: usize,
    m: usize,
    k: usize,
    x: &[f32],
    y: &mut [f32],
) {
    let num_groups = k >> 5;
    let q_stride = k >> 3;
    let s_stride = k >> 6;
    for row in 0..m {
        let q_row = q_u32_off + row * q_stride;
        let s_row = s_u32_off + row * s_stride;
        let mut acc = 0.0_f32;
        for g in 0..num_groups {
            let s_word = shard[s_row + (g >> 1)];
            let s_bits = if (g & 1) == 0 {
                (s_word & 0xFFFF) as u16
            } else {
                (s_word >> 16) as u16
            };
            let scale = f16_bits_to_f32(s_bits);
            let qb = q_row + g * 4;
            let xb = g * 32;
            let mut g_acc = 0.0_f32;
            for w in 0..4 {
                let p = shard[qb + w];
                let o = xb + w * 8;
                g_acc += ((p & 0xF) as f32 - 8.0) * x[o];
                g_acc += (((p >> 4) & 0xF) as f32 - 8.0) * x[o + 1];
                g_acc += (((p >> 8) & 0xF) as f32 - 8.0) * x[o + 2];
                g_acc += (((p >> 12) & 0xF) as f32 - 8.0) * x[o + 3];
                g_acc += (((p >> 16) & 0xF) as f32 - 8.0) * x[o + 4];
                g_acc += (((p >> 20) & 0xF) as f32 - 8.0) * x[o + 5];
                g_acc += (((p >> 24) & 0xF) as f32 - 8.0) * x[o + 6];
                g_acc += (((p >> 28) & 0xF) as f32 - 8.0) * x[o + 7];
            }
            acc += g_acc * scale;
        }
        y[row] = acc;
    }
}

pub fn q8_0_matvec_cpu(
    shard: &[u32],
    q_u32_off: usize,
    s_u32_off: usize,
    m: usize,
    k: usize,
    x: &[f32],
    y: &mut [f32],
) {
    let num_groups = k >> 5;
    let q_stride = k >> 2;
    let s_stride = k >> 6;
    for row in 0..m {
        let q_row = q_u32_off + row * q_stride;
        let s_row = s_u32_off + row * s_stride;
        let mut acc = 0.0_f32;
        for g in 0..num_groups {
            let s_word = shard[s_row + (g >> 1)];
            let s_bits = if (g & 1) == 0 {
                (s_word & 0xFFFF) as u16
            } else {
                (s_word >> 16) as u16
            };
            let scale = f16_bits_to_f32(s_bits);
            let qb = q_row + g * 8;
            let xb = g * 32;
            let mut g_acc = 0.0_f32;
            for w in 0..8 {
                let p = shard[qb + w];
                let o = xb + w * 4;
                g_acc += f32::from((p & 0xFF) as i8) * x[o];
                g_acc += f32::from(((p >> 8) & 0xFF) as i8) * x[o + 1];
                g_acc += f32::from(((p >> 16) & 0xFF) as i8) * x[o + 2];
                g_acc += f32::from(((p >> 24) & 0xFF) as i8) * x[o + 3];
            }
            acc += g_acc * scale;
        }
        y[row] = acc;
    }
}

pub fn rms_norm_slice(x: &[f32], out: &mut [f32], eps: f32) {
    let ss: f32 = x.iter().map(|&v| v * v).sum();
    let inv = 1.0 / (ss / (x.len() as f32) + eps).sqrt();
    for (o, &v) in out.iter_mut().zip(x.iter()) {
        *o = v * inv;
    }
}

fn rms_norm_inplace(x: &mut [f32], eps: f32) {
    let ss: f32 = x.iter().map(|&v| v * v).sum();
    let inv = 1.0 / (ss / (x.len() as f32) + eps).sqrt();
    for v in x.iter_mut() {
        *v *= inv;
    }
}

struct LayerOffsets {
    shard: usize,
    c_attn_q: usize,
    c_attn_s: usize,
    c_proj_q: usize,
    c_proj_s: usize,
    c_fc_q: usize,
    c_fc_s: usize,
    mlp_proj_q: usize,
    mlp_proj_s: usize,
    c_gate: Vec<f32>,
    alpha_attn: f32,
    alpha_mlp: f32,
    v_lam: Vec<f32>,
    x0_lam_r: f32,
    x0_lam_0: f32,
}

pub struct CpuBackend {
    manifest: Manifest,
    shards: Vec<Vec<u32>>,
    wte_q: usize,
    wte_s: usize,
    layers: Vec<LayerOffsets>,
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

impl CpuBackend {
    pub fn new(
        manifest: Manifest,
        raw_shards: Vec<Vec<u8>>,
        max_seq: usize,
    ) -> Result<Self, String> {
        let cfg = &manifest.config;
        let max_seq = max_seq.min(cfg.seq_len);
        let kv_dim = cfg.n_kv_head * (cfg.n_embd / cfg.n_head);

        let (_, wte_q) = manifest.u32_offset("wte.quants")?;
        let (_, wte_s) = manifest.u32_offset("wte.scales")?;

        let mut layers = Vec::with_capacity(cfg.n_layer);
        for i in 0..cfg.n_layer {
            let (shard, c_attn_q) =
                manifest.u32_offset(&format!("blocks.{i}.attn.c_attn.weight.quants"))?;
            let (_, c_attn_s) =
                manifest.u32_offset(&format!("blocks.{i}.attn.c_attn.weight.scales"))?;
            let (_, c_proj_q) =
                manifest.u32_offset(&format!("blocks.{i}.attn.c_proj.weight.quants"))?;
            let (_, c_proj_s) =
                manifest.u32_offset(&format!("blocks.{i}.attn.c_proj.weight.scales"))?;
            let (_, c_fc_q) = manifest.u32_offset(&format!("blocks.{i}.mlp.c_fc.weight.quants"))?;
            let (_, c_fc_s) = manifest.u32_offset(&format!("blocks.{i}.mlp.c_fc.weight.scales"))?;
            let (_, mlp_proj_q) =
                manifest.u32_offset(&format!("blocks.{i}.mlp.c_proj.weight.quants"))?;
            let (_, mlp_proj_s) =
                manifest.u32_offset(&format!("blocks.{i}.mlp.c_proj.weight.scales"))?;

            let c_gate = manifest
                .f32_slice(&raw_shards, &format!("blocks.{i}.attn.c_gate.weight"))?
                .to_vec();
            let alpha_attn = manifest.f32_scalar(&raw_shards, &format!("blocks.{i}.alpha_attn"))?;
            let alpha_mlp = manifest.f32_scalar(&raw_shards, &format!("blocks.{i}.alpha_mlp"))?;
            let v_lam = if i > 0 && cfg.use_value_residual {
                manifest
                    .f32_slice(&raw_shards, &format!("blocks.{i}.attn.v_lambda_logit"))?
                    .iter()
                    .map(|&v| 1.0 / (1.0 + (-v).exp()))
                    .collect()
            } else {
                vec![0.0; cfg.n_kv_head]
            };
            let (x0_lam_r, x0_lam_0) = if i > 0 && cfg.use_x0_skip {
                (
                    manifest.f32_scalar(&raw_shards, &format!("blocks.{i}.x0_lambda_r"))?,
                    manifest.f32_scalar(&raw_shards, &format!("blocks.{i}.x0_lambda_0"))?,
                )
            } else {
                (1.0, 0.0)
            };

            layers.push(LayerOffsets {
                shard,
                c_attn_q: c_attn_q as usize,
                c_attn_s: c_attn_s as usize,
                c_proj_q: c_proj_q as usize,
                c_proj_s: c_proj_s as usize,
                c_fc_q: c_fc_q as usize,
                c_fc_s: c_fc_s as usize,
                mlp_proj_q: mlp_proj_q as usize,
                mlp_proj_s: mlp_proj_s as usize,
                c_gate,
                alpha_attn,
                alpha_mlp,
                v_lam,
                x0_lam_r,
                x0_lam_0,
            });
        }

        let shards: Vec<Vec<u32>> = raw_shards
            .into_iter()
            .map(|b| bytemuck::cast_slice::<u8, u32>(&b).to_vec())
            .collect();

        Ok(Self {
            shards,
            wte_q: wte_q as usize,
            wte_s: wte_s as usize,
            layers,
            max_seq,
            k_cache: vec![0.0; cfg.n_layer * max_seq * kv_dim],
            v_cache: vec![0.0; cfg.n_layer * max_seq * kv_dim],
            x: vec![0.0; cfg.n_embd],
            x0: vec![0.0; cfg.n_embd],
            h: vec![0.0; cfg.n_embd],
            qkv: vec![0.0; cfg.n_embd + 2 * kv_dim],
            v0: vec![0.0; kv_dim],
            attn_y: vec![0.0; cfg.n_embd],
            attn_out: vec![0.0; cfg.n_embd],
            mlp_h: vec![0.0; cfg.mlp_hidden],
            mlp_out: vec![0.0; cfg.n_embd],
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

        // 1. Dequantize wte[tok_id] (Q8_0)
        let s0 = &self.shards[0];
        let num_g = d >> 5;
        let q_row = self.wte_q + (tok_id as usize) * (d >> 2);
        let s_row = self.wte_s + (tok_id as usize) * (d >> 6);
        for g in 0..num_g {
            let sw = s0[s_row + (g >> 1)];
            let sb = if (g & 1) == 0 {
                (sw & 0xFFFF) as u16
            } else {
                (sw >> 16) as u16
            };
            let sc = f16_bits_to_f32(sb);
            for w in 0..8 {
                let p = s0[q_row + g * 8 + w];
                let o = g * 32 + w * 4;
                for j in 0..4 {
                    let v = f32::from(((p >> (j * 8)) & 0xFF) as i8) * sc;
                    self.x[o + j] = v;
                    self.x0[o + j] = v;
                }
            }
        }

        // Precompute RoPE cos/sin for `pos`
        let mut rope_cos = vec![0.0_f32; half];
        let mut rope_sin = vec![0.0_f32; half];
        for j in 0..half {
            let freq = (pos as f32) / cfg.rope_base.powf((2 * j) as f32 / (hd as f32));
            rope_cos[j] = freq.cos();
            rope_sin[j] = freq.sin();
        }

        // 2. 24 Transformer layers
        for i in 0..cfg.n_layer {
            let lyr = &self.layers[i];
            if i > 0 && cfg.use_x0_skip {
                for j in 0..d {
                    self.x[j] = lyr.x0_lam_r * self.x[j] + lyr.x0_lam_0 * self.x0[j];
                }
            }
            rms_norm_slice(&self.x, &mut self.h, cfg.rms_eps);

            let shard = &self.shards[lyr.shard];
            q4_0_matvec_cpu(
                shard,
                lyr.c_attn_q,
                lyr.c_attn_s,
                d + 2 * kv_dim,
                d,
                &self.h,
                &mut self.qkv,
            );

            // Half-split RoPE + QK-Norm on Q
            for h in 0..cfg.n_head {
                let qh = &mut self.qkv[h * hd..(h + 1) * hd];
                for j in 0..half {
                    let x1 = qh[j];
                    let x2 = qh[j + half];
                    qh[j] = x1 * rope_cos[j] - x2 * rope_sin[j];
                    qh[j + half] = x1 * rope_sin[j] + x2 * rope_cos[j];
                }
                if cfg.use_qk_norm {
                    rms_norm_inplace(qh, cfg.rms_eps);
                }
            }

            // Half-split RoPE + QK-Norm on K + Value Residual on V + KV-cache write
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
                if cfg.use_qk_norm {
                    rms_norm_inplace(kh, cfg.rms_eps);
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
                    let lam = lyr.v_lam[kvh];
                    for j in 0..hd {
                        let v_raw = self.qkv[v_off + j];
                        self.v_cache[cache_off + j] =
                            (1.0 - lam) * v_raw + lam * self.v0[kvh * hd + j];
                    }
                }
            }

            // GQA causal attention + per-head AttnGate
            let sm_scale = 1.0 / (hd as f32).sqrt();
            for h in 0..cfg.n_head {
                let kvh = h / gqa_ratio;
                let qh = &self.qkv[h * hd..(h + 1) * hd];
                let mut g_dot = 0.0_f32;
                let g_row = &lyr.c_gate[h * d..(h + 1) * d];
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

            q4_0_matvec_cpu(
                shard,
                lyr.c_proj_q,
                lyr.c_proj_s,
                d,
                d,
                &self.attn_y,
                &mut self.attn_out,
            );
            for j in 0..d {
                self.x[j] += lyr.alpha_attn * self.attn_out[j];
            }

            rms_norm_slice(&self.x, &mut self.h, cfg.rms_eps);
            q4_0_matvec_cpu(
                shard,
                lyr.c_fc_q,
                lyr.c_fc_s,
                cfg.mlp_hidden,
                d,
                &self.h,
                &mut self.mlp_h,
            );
            for v in &mut self.mlp_h {
                let r = v.max(0.0);
                *v = r * r;
            }
            q4_0_matvec_cpu(
                shard,
                lyr.mlp_proj_q,
                lyr.mlp_proj_s,
                d,
                cfg.mlp_hidden,
                &self.mlp_h,
                &mut self.mlp_out,
            );
            for j in 0..d {
                self.x[j] += lyr.alpha_mlp * self.mlp_out[j];
            }
        }

        self.pos += 1;
        if compute_logits {
            rms_norm_slice(&self.x, &mut self.h, cfg.rms_eps);
            q8_0_matvec_cpu(
                &self.shards[0],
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
