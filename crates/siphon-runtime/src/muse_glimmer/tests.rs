use std::{path::PathBuf, time::Instant};

use anyhow::Context as _;
use cudarc::driver::{DevicePtr as _, sys};
use siphon::{Checkpoint, SamplingParams};

use crate::{gpu::KernelArgs, nvfp4_host::HostNvfp4Table};

use super::launch::lcfg;
use super::weights::load_nvfp4;
use super::*;

fn cuda_mem_used_bytes() -> Result<(usize, usize)> {
    let mut free = 0usize;
    let mut total = 0usize;
    // SAFETY: valid mutable pointers for CUDA driver memory query.
    unsafe { sys::cuMemGetInfo_v2(&raw mut free, &raw mut total) }
        .result()
        .context("cuMemGetInfo_v2")?;
    Ok((total.saturating_sub(free), total))
}

#[test]
#[ignore = "requires CUDA GPU and SIPHON_MODEL pointing to Muse-Glimmer-1.5-30B-NVFP4"]
fn cuda_host_embed_bit_exact_vs_gpu_kernel() -> Result<()> {
    let model_dir = PathBuf::from(
        std::env::var("SIPHON_MODEL")
            .context("set SIPHON_MODEL to Muse-Glimmer-1.5-30B-NVFP4 directory")?,
    );
    let cfg = MuseGlimmerConfig::load(&model_dir)?;
    let gpu = Gpu::new(0)?;
    let profile = ModelKernelProfile::MuseGlimmer(MuseGlimmerProfile {
        hidden_size: cfg.hidden_size,
        intermediate_size: cfg.intermediate_size,
        n_layers: cfg.num_hidden_layers,
        rms_norm_eps: cfg.rms_norm_eps,
    });
    let modules = Cubins::for_profile(&profile)?;
    let module = modules.load(gpu.context(), "muse_glimmer", None)?;
    let embed_fn = modules.load_function(gpu.context(), &module, "laminar_embed_nvfp4_bf16")?;

    let ckpt = Checkpoint::open(&model_dir)?;
    let pfx = cfg.weight_prefix();
    let h = cfg.hidden_size;
    let host_tbl = HostNvfp4Table::load(&ckpt, &format!("{pfx}embed_tokens"), cfg.vocab_size, h)?;
    let gpu_tbl = load_nvfp4(
        gpu.stream(),
        &ckpt,
        &format!("{pfx}embed_tokens"),
        cfg.vocab_size,
        h,
    )?;

    let test_toks: Vec<u32> = vec![
        0, 1, 42, 1024, 50_000, 100_000, 199_999, 200_000, 200_001, 200_008, 200_092, 201_818,
        201_818, 201_818, 202_047,
    ];
    let n = test_toks.len();
    let stream = gpu.stream();
    let d_toks = stream.clone_htod(&test_toks)?;
    let d_out = stream.alloc_zeros::<u8>(n * h * 2)?;

    for apply_norm in [false, true] {
        let mut host_out = vec![0u8; n * h * 2];
        host_tbl.dequant_rows_to_bf16_bytes(
            &test_toks,
            apply_norm,
            cfg.rms_norm_eps,
            &mut host_out,
        )?;

        let mut a = KernelArgs::default();
        a.arg(d_toks.device_ptr(stream).0)
            .arg(gpu_tbl.w_u8.device_ptr(stream).0)
            .arg(gpu_tbl.sc_u8.device_ptr(stream).0)
            .arg(d_out.device_ptr(stream).0)
            .arg(gpu_tbl.gs2)
            .arg(cfg.rms_norm_eps)
            .arg(h as u32)
            .arg(n as u32)
            .arg(u32::from(apply_norm));
        // SAFETY: matches `laminar_embed_nvfp4_bf16`.
        unsafe {
            a.launch(stream, &embed_fn, lcfg((n as u32, 1, 1), (256, 1, 1)))?;
        }
        let mut gpu_out = vec![0u8; n * h * 2];
        stream.memcpy_dtoh(&d_out, &mut gpu_out)?;

        let mut mismatches = 0usize;
        let mut max_ulp = 0u32;
        for (hc, gc) in host_out
            .as_chunks::<2>()
            .0
            .iter()
            .zip(gpu_out.as_chunks::<2>().0.iter())
        {
            let hb = u16::from_le_bytes(*hc);
            let gb = u16::from_le_bytes(*gc);
            if hb != gb {
                mismatches += 1;
                max_ulp = max_ulp.max(u32::from(hb.abs_diff(gb)));
            }
        }
        eprintln!(
            "[embed-parity] apply_norm={apply_norm}: mismatches={mismatches}/{}, max_bf16_ulp={max_ulp}",
            n * h
        );
        if apply_norm {
            assert!(
                max_ulp <= 1,
                "normed embed_tokens differed by >1 BF16 ULP ({max_ulp})"
            );
        } else {
            assert_eq!(mismatches, 0, "raw embed_tokens must be 100% bit-exact");
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires CUDA GPU, SIPHON_MODEL, and SIPHON_DFLASH"]
fn cuda_dflash2_4096_swa_wrap_64_token_greedy_parity() -> Result<()> {
    let model_dir = PathBuf::from(
        std::env::var("SIPHON_MODEL")
            .context("set SIPHON_MODEL to Muse-Glimmer-1.5-30B-NVFP4 directory")?,
    );
    let dflash_dir = PathBuf::from(
        std::env::var("SIPHON_DFLASH")
            .context("set SIPHON_DFLASH to Muse-Glimmer-1.5-30B-NVFP4-assistant directory")?,
    );
    let mut model = MuseGlimmerCudaModel::new(
        &model_dir,
        Some(&dflash_dir),
        MuseGlimmerKvMode::Nvfp4,
        8192,
    )?;

    // Build a deterministic 4096-token prompt (> 2048 so SWA ring wraps!).
    let base_prompt: Vec<u32> = vec![
        200_000, 128_000, 200_006, 9125, 200_007, 1500, 220, 330, 440, 550, 660, 770, 880, 990,
        1100, 1200,
    ];
    let mut prompt_ids = Vec::with_capacity(4096);
    prompt_ids.push(model.config().bos_token_id);
    while prompt_ids.len() < 4096 {
        let idx = prompt_ids.len();
        prompt_ids.push(base_prompt[idx % base_prompt.len()] % 50_000 + 100);
    }

    let greedy = SamplingParams {
        temperature: 0.0,
        top_p: 1.0,
        min_p: 0.0,
        top_k: 0,
        seed: 42,
    };

    // 1. Plain M=1 greedy baseline (64 tokens)
    let mut rng_a = 42u64;
    let first_logits = model.prefill(&prompt_ids)?;
    let mut next = sample_logits_host(&first_logits, &greedy, &mut rng_a);
    let mut plain_toks = Vec::with_capacity(64);
    plain_toks.push(next);
    for _ in 1..64 {
        next = model.step_greedy(next)?;
        plain_toks.push(next);
    }

    // 2. DFlash-2 greedy speculative decode (64 tokens) starting at pos = 4096!
    model.reset();
    let mut rng_b = 42u64;
    let first_logits_s = model.prefill(&prompt_ids)?;
    let mut anchor = sample_logits_host(&first_logits_s, &greedy, &mut rng_b);
    let mut spec_toks = Vec::with_capacity(64);
    spec_toks.push(anchor);
    let mut total_acc = 0usize;
    let mut total_prop = 0usize;
    let mut rounds = 0usize;
    let t_dec = Instant::now();
    while spec_toks.len() < 64 {
        let res = model.step_dflash2(anchor, &greedy, &mut rng_b)?;
        total_acc += res.accepted_drafts;
        total_prop += res.proposed_drafts;
        rounds += 1;
        for &t in &res.emitted {
            if spec_toks.len() < 64 {
                spec_toks.push(t);
            }
            anchor = t;
        }
    }
    let dec_s = t_dec.elapsed().as_secs_f64();
    let matches = plain_toks
        .iter()
        .zip(&spec_toks)
        .filter(|(a, b)| a == b)
        .count();
    eprintln!(
        "[swa-wrap-4096-parity] matched={matches}/64 | rounds={rounds} | accept={total_acc}/{total_prop} ({:.2} tok/round) | speed={:.1} tok/s",
        63.0 / rounds.max(1) as f64,
        63.0 / dec_s.max(1e-9),
    );
    assert_eq!(
        plain_toks, spec_toks,
        "DFlash-2 diverged from plain M=1 decode after SWA-2048 wrap (matched {matches}/64)"
    );
    Ok(())
}

#[test]
#[ignore = "requires CUDA GPU (>= 24 GiB), SIPHON_MODEL, and SIPHON_DFLASH"]
fn cuda_1m_dflash2_vision_vram_and_4k_peak_proof() -> Result<()> {
    let model_dir = PathBuf::from(
        std::env::var("SIPHON_MODEL")
            .context("set SIPHON_MODEL to Muse-Glimmer-1.5-30B-NVFP4 directory")?,
    );
    let dflash_dir = PathBuf::from(
        std::env::var("SIPHON_DFLASH")
            .context("set SIPHON_DFLASH to Muse-Glimmer-1.5-30B-NVFP4-assistant directory")?,
    );
    let mut model = MuseGlimmerCudaModel::new(
        &model_dir,
        Some(&dflash_dir),
        MuseGlimmerKvMode::Nvfp4,
        1_048_576,
    )?;
    model.attach_vision(&model_dir)?;

    let budget = model.vram_budget();
    let idle_mem = model.backend().gpu.memory()?;
    let (idle_used, total_vram) = cuda_mem_used_bytes()?;
    let gib = 1024.0 * 1024.0 * 1024.0;
    let mib = 1024.0 * 1024.0;
    eprintln!(
        "[vram-1m-proof] IDLE: driver_used={:.3} GiB ({:.1} MiB) / {:.2} GiB | pool_used={:.3} GiB ({:.1} MiB) | actual_alloc={:.3} GiB | idle_bound={:.3} GiB | peak_4k_bound={:.3} GiB",
        idle_used as f64 / gib,
        idle_used as f64 / mib,
        total_vram as f64 / gib,
        idle_mem.pool_used as f64 / gib,
        idle_mem.pool_used as f64 / mib,
        model.actual_allocated_vram_bytes() as f64 / gib,
        budget.idle_vram_bytes() as f64 / gib,
        budget.worst_case_peak_vram_bytes() as f64 / gib,
    );

    // Synthesize a worst-case 4K (128x128 patches = 4096 merged tokens) image and monitor peak VRAM.
    let grid_h = 128usize;
    let grid_w = 128usize;
    let n_patches = grid_h * grid_w;
    let patches = vec![0.25_f32; n_patches * 1176];
    let img = siphon::muse_glimmer_vision::MuseGlimmerPreparedImage {
        grid_h,
        grid_w,
        merged_tokens: 4096,
        patches,
        hash: [7u8; 32],
    };

    // Measure VRAM right after reserving 16,384 patches + encoding 4K image.
    let vis = model
        .backend_mut()
        .vision
        .as_mut()
        .expect("vision attached");
    vis.reserve(n_patches)?;
    let (reserved_used, _) = cuda_mem_used_bytes()?;
    let out_emb = vis.encode_image_bf16(&img)?;
    let (post_encode_with_out_used, _) = cuda_mem_used_bytes()?;
    let post_encode_mem = model.backend().gpu.memory()?;
    drop(out_emb);
    model.backend().gpu.trim_mem_pool()?;
    let (after_drop_used, _) = cuda_mem_used_bytes()?;
    let after_drop_mem = model.backend().gpu.memory()?;

    let observed_peak = reserved_used.max(post_encode_with_out_used).max(idle_used);
    eprintln!(
        "[vram-1m-proof] 4K ENCODE: reserved_used={:.3} GiB ({:.1} MiB), post_encode_with_out={:.3} GiB ({:.1} MiB, pool_used={:.1} MiB), after_drop={:.3} GiB ({:.1} MiB, pool_used={:.1} MiB), peak_delta={:.1} MiB",
        reserved_used as f64 / gib,
        reserved_used as f64 / mib,
        post_encode_with_out_used as f64 / gib,
        post_encode_with_out_used as f64 / mib,
        post_encode_mem.pool_used as f64 / mib,
        after_drop_used as f64 / gib,
        after_drop_used as f64 / mib,
        after_drop_mem.pool_used as f64 / mib,
        observed_peak.saturating_sub(idle_used) as f64 / mib,
    );
    assert_eq!(
        after_drop_mem.pool_used, idle_mem.pool_used,
        "VisionScratch + output must return pool_used to exact idle level after drop"
    );
    let max_allowed_bytes: usize = 23_347 * 1024 * 1024; // 22.80 GiB
    assert!(
        observed_peak < max_allowed_bytes,
        "1M + DFlash-2 + 4K vision peak ({:.3} GiB) exceeded 22.8 GiB!",
        observed_peak as f64 / gib,
    );
    Ok(())
}
