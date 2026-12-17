//! The vision tower.
//!
//! `attention_matches_f64` checks the bidirectional attention kernel against an F64
//! softmax over the same BF16 inputs. The kernel rounds the probabilities to BF16 before
//! multiplying them with the values (relative error 2^-9 each) and rounds its output to
//! BF16, so it stays within about 2^-8 of the largest value magnitude.
//!
//! `tower_matches_transformers` runs the whole tower on the six images of
//! `reference/fixtures/vision/` and compares the projected embeddings with Transformers in
//! F32, next to mlx-vlm in BF16 (see docs/vision.md). It needs the checkpoint and the full
//! fixtures that `reference/vision_capture.py capture` writes, so it is ignored by default:
//!
//! ```sh
//! SIPHON_MODEL=<model-dir> SIPHON_VISION_FIXTURES=<capture-dir> \
//!     cargo test --release -p siphon-runtime --test vision -- --ignored --nocapture
//! ```

#![cfg(any(target_os = "linux", target_os = "windows"))]

use std::{env, fs, path::PathBuf, time::Instant};

use anyhow::Context as _;
use half::bf16;
use safetensors::{Dtype, SafeTensors};
use siphon::{Checkpoint, Qwen4VisionConfig, memory};
use siphon_runtime::{
    Gpu,
    ops::{
        qwen4::vision::{
            DIM as Q4_DIM, HEAD_DIM as Q4_HEAD_DIM, HEAD_DIM_PAD as Q4_HEAD_DIM_PAD,
            HEADS as Q4_HEADS, OUT_DIM as Q4_OUT_DIM, Qwen4VisionOps,
        },
        vision::{DIM, HEAD_DIM, HEADS, Vision},
    },
    qwen4::Qwen4VisionTower,
    vision::{PreparedImage, VisionFormat, VisionTower},
};

/// Uniform pseudo-random values in [-scale, scale), rounded to BF16.
fn values(seed: u64, n: usize, scale: f32) -> Vec<bf16> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let unit = (s >> 40) as f32 / (1u64 << 24) as f32;
            bf16::from_f32((2.0 * unit - 1.0) * scale)
        })
        .collect()
}

/// softmax(q k^T) v per head in F64, over rows of `[rows, 1024]`.
fn attention_f64(q: &[bf16], k: &[bf16], v: &[bf16], rows: usize) -> Vec<f64> {
    let mut out = vec![0.0; rows * DIM];
    let mut scores = vec![0.0f64; rows];
    for h in 0..HEADS {
        for i in 0..rows {
            let qi = &q[i * DIM + h * HEAD_DIM..][..HEAD_DIM];
            for (j, s) in scores.iter_mut().enumerate() {
                let kj = &k[j * DIM + h * HEAD_DIM..][..HEAD_DIM];
                *s = qi
                    .iter()
                    .zip(kj)
                    .map(|(a, b)| f64::from(a.to_f32()) * f64::from(b.to_f32()))
                    .sum();
            }
            let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mut total = 0.0;
            for s in &mut scores {
                *s = (*s - max).exp();
                total += *s;
            }
            let o = &mut out[i * DIM + h * HEAD_DIM..][..HEAD_DIM];
            for (j, s) in scores.iter().enumerate() {
                let vj = &v[j * DIM + h * HEAD_DIM..][..HEAD_DIM];
                for (od, vd) in o.iter_mut().zip(vj) {
                    *od += s / total * f64::from(vd.to_f32());
                }
            }
        }
    }
    out
}

#[test]
fn attention_matches_f64() -> anyhow::Result<()> {
    let gpu = Gpu::new(0)?;
    let stream = gpu.stream();
    let vision = Vision::load(gpu.context())?;
    // Partial and whole key tiles of 64, and more than one query block.
    for (seed, rows) in [1usize, 2, 63, 64, 65, 200, 577].into_iter().enumerate() {
        let seed = seed as u64 * 3;
        // Queries carry the 1/8 scale; scores spread over a few units.
        let q = values(seed + 1, rows * DIM, 0.25);
        let k = values(seed + 2, rows * DIM, 2.0);
        let v = values(seed + 3, rows * DIM, 2.0);
        let qd = stream.clone_htod(&q)?;
        let kd = stream.clone_htod(&k)?;
        let vd = stream.clone_htod(&v)?;
        let mut out = stream.alloc_zeros::<bf16>(rows * DIM)?;
        vision.attention(
            stream,
            &qd.as_view(),
            &kd.as_view(),
            &vd.as_view(),
            &mut out.as_view_mut(),
        )?;
        let got = stream.clone_dtoh(&out)?;
        let want = attention_f64(&q, &k, &v, rows);
        let (mut max, mut sum) = (0.0f64, 0.0f64);
        for (g, w) in got.iter().zip(&want) {
            let e = (f64::from(g.to_f32()) - w).abs();
            max = max.max(e);
            sum += e;
        }
        let mean = sum / want.len() as f64;
        println!("rows {rows}: max {max:.3e}, mean {mean:.3e}");
        // Values reach 2, so 2^-8 of it is 7.8e-3. With few keys the probabilities'
        // rounding errors do not average out, and the output's own rounding (half a BF16
        // ulp, 2^-8 near 1) dominates the mean.
        assert!(
            max < 8e-3 && mean < 2e-3,
            "rows {rows}: max {max}, mean {mean}"
        );
    }
    Ok(())
}

/// The tensors `reference/vision_capture.py capture` saved for one image.
struct Fixture(Vec<u8>);

impl Fixture {
    fn f64(&self, key: &str) -> anyhow::Result<Vec<f64>> {
        let tensors = SafeTensors::deserialize(&self.0)?;
        let view = tensors
            .tensor(key)
            .with_context(|| format!("{key} missing"))?;
        anyhow::ensure!(view.dtype() == Dtype::F32, "{key} is {:?}", view.dtype());
        Ok(view
            .data()
            .as_chunks()
            .0
            .iter()
            .map(|b| f64::from(f32::from_le_bytes(*b)))
            .collect())
    }
}

/// The image `name` of `reference/fixtures/vision/` as the reference prepared it.
fn image(dir: &str, name: &str) -> anyhow::Result<(PreparedImage, Fixture)> {
    let json = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join(format!("../../reference/fixtures/vision/{name}.json"));
    let meta: serde_json::Value = serde_json::from_str(&fs::read_to_string(&json)?)?;
    let grid: Vec<usize> = meta["grid"]
        .as_array()
        .context("no grid")?
        .iter()
        .map(|v| v.as_u64().map(|v| v as usize).context("grid entry"))
        .collect::<anyhow::Result<_>>()?;
    let fixture = Fixture(fs::read(format!("{dir}/{name}.safetensors"))?);
    let patches = fixture
        .f64("patches")?
        .into_iter()
        .map(|x| x as f32)
        .collect();
    let image = PreparedImage {
        grid: [grid[0], grid[1], grid[2]],
        patches,
        hash: [0; 32],
    };
    Ok((image, fixture))
}

/// How far `got` is from `want`, both `[rows, width]`.
struct Error {
    max: f64,
    mean: f64,
    /// sqrt(sum (got - want)^2 / sum want^2).
    rel_rms: f64,
    cosine: f64,
    /// The lowest cosine similarity of one row.
    row_cosine: f64,
}

fn compare(got: &[f64], want: &[f64], width: usize) -> Error {
    let cos = |a: &[f64], b: &[f64]| {
        let dot: f64 = a.iter().zip(b).map(|(x, y)| x * y).sum();
        let aa: f64 = a.iter().map(|x| x * x).sum();
        let bb: f64 = b.iter().map(|x| x * x).sum();
        dot / (aa.sqrt() * bb.sqrt())
    };
    let diff2: f64 = got.iter().zip(want).map(|(g, w)| (g - w) * (g - w)).sum();
    let want2: f64 = want.iter().map(|w| w * w).sum();
    Error {
        max: got
            .iter()
            .zip(want)
            .map(|(g, w)| (g - w).abs())
            .fold(0.0, f64::max),
        mean: got
            .iter()
            .zip(want)
            .map(|(g, w)| (g - w).abs())
            .sum::<f64>()
            / want.len() as f64,
        rel_rms: (diff2 / want2).sqrt(),
        cosine: cos(got, want),
        row_cosine: got
            .chunks(width)
            .zip(want.chunks(width))
            .map(|(g, w)| cos(g, w))
            .fold(1.0, f64::min),
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "max {:.4}, mean {:.5}, rel RMS {:.2}%, cosine {:.6}, lowest row {:.4}",
            self.max,
            self.mean,
            100.0 * self.rel_rms,
            self.cosine,
            self.row_cosine
        )
    }
}

#[test]
#[ignore = "needs the checkpoint (SIPHON_MODEL) and the capture (SIPHON_VISION_FIXTURES)"]
fn tower_matches_transformers() -> anyhow::Result<()> {
    let model = env::var("SIPHON_MODEL").context("set SIPHON_MODEL")?;
    let dir = env::var("SIPHON_VISION_FIXTURES").context("set SIPHON_VISION_FIXTURES")?;
    let checkpoint = Checkpoint::open(&model)?;
    let gpu = Gpu::new(0)?;
    let names = ["tiny", "alpha", "tall", "square", "screenshot", "huge"];
    let format = VisionFormat::Bf16;
    let before = gpu.memory()?.pool_used;
    let mut tower = VisionTower::load(&gpu, &checkpoint, format)?;
    let weights = gpu.memory()?.pool_used - before;
    println!(
        "{format}: weights {weights} bytes, planned {}",
        memory::vision_weight_bytes(format)
    );
    assert!(weights.abs_diff(memory::vision_weight_bytes(format)) < 1 << 20);
    for name in names {
        let (image, fixture) = image(&dir, name)?;
        let out = tower.encode(&image)?;
        let got: Vec<f64> = gpu
            .stream()
            .clone_dtoh(&out)?
            .iter()
            .map(|x| f64::from(x.to_f32()))
            .collect();
        let want = fixture.f64("f32.projected")?;
        assert_eq!(got.len(), want.len());
        let ours = compare(&got, &want, memory::VISION_OUT);
        let mlx = compare(&fixture.f64("bf16.projected")?, &want, memory::VISION_OUT);
        println!("{format} {name} ({} tokens): {ours}", image.tokens());
        println!("  mlx-vlm BF16: {mlx}");
        // The tower must do at least as well as mlx-vlm in BF16.
        assert!(
            ours.rel_rms <= mlx.rel_rms,
            "{format} {name}: relative RMS {} against mlx-vlm's {}",
            ours.rel_rms,
            mlx.rel_rms
        );
    }
    Ok(())
}

/// F64 attention over head-major padded `[16, rows, 80]` inputs (`head_dim = 72`),
/// producing row-major `[rows, 1152]`.
fn qwen4_attention_f64(q_hm: &[bf16], k_hm: &[bf16], v_hm: &[bf16], rows: usize) -> Vec<f64> {
    let mut out = vec![0.0; rows * Q4_DIM];
    let mut scores = vec![0.0f64; rows];
    for h in 0..Q4_HEADS {
        let base = h * rows * Q4_HEAD_DIM_PAD;
        for i in 0..rows {
            let qi = &q_hm[base + i * Q4_HEAD_DIM_PAD..][..Q4_HEAD_DIM];
            for (j, s) in scores.iter_mut().enumerate() {
                let kj = &k_hm[base + j * Q4_HEAD_DIM_PAD..][..Q4_HEAD_DIM];
                *s = qi
                    .iter()
                    .zip(kj)
                    .map(|(a, b)| f64::from(a.to_f32()) * f64::from(b.to_f32()))
                    .sum();
            }
            let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mut total = 0.0;
            for s in &mut scores {
                *s = (*s - max).exp();
                total += *s;
            }
            let o = &mut out[i * Q4_DIM + h * Q4_HEAD_DIM..][..Q4_HEAD_DIM];
            for (j, s) in scores.iter().enumerate() {
                let vj = &v_hm[base + j * Q4_HEAD_DIM_PAD..][..Q4_HEAD_DIM];
                for (od, vd) in o.iter_mut().zip(vj) {
                    *od += s / total * f64::from(vd.to_f32());
                }
            }
        }
    }
    out
}

fn padded_hm_values(seed: u64, rows: usize, scale: f32) -> Vec<bf16> {
    let raw = values(seed, Q4_HEADS * rows * Q4_HEAD_DIM, scale);
    let mut out = vec![bf16::ZERO; Q4_HEADS * rows * Q4_HEAD_DIM_PAD];
    for h in 0..Q4_HEADS {
        for r in 0..rows {
            let src = &raw[(h * rows + r) * Q4_HEAD_DIM..][..Q4_HEAD_DIM];
            let dst = &mut out[(h * rows + r) * Q4_HEAD_DIM_PAD..][..Q4_HEAD_DIM];
            dst.copy_from_slice(src);
        }
    }
    out
}

#[test]
fn qwen4_vision_attention_matches_f64() -> anyhow::Result<()> {
    let gpu = Gpu::new(0)?;
    let stream = gpu.stream();
    let ops = Qwen4VisionOps::load(gpu.context())?;
    for (seed, rows) in [4usize, 60, 64, 68, 224, 576].into_iter().enumerate() {
        let seed = 100 + seed as u64 * 3;
        let q = padded_hm_values(seed + 1, rows, 0.25);
        let k = padded_hm_values(seed + 2, rows, 2.0);
        let v = padded_hm_values(seed + 3, rows, 2.0);
        let qd = stream.clone_htod(&q)?;
        let kd = stream.clone_htod(&k)?;
        let vd = stream.clone_htod(&v)?;
        let mut out = stream.alloc_zeros::<bf16>(rows * Q4_DIM)?;
        ops.attention(
            stream,
            &qd.as_view(),
            &kd.as_view(),
            &vd.as_view(),
            &mut out.as_view_mut(),
            rows,
        )?;
        let got = stream.clone_dtoh(&out)?;
        let want = qwen4_attention_f64(&q, &k, &v, rows);
        let (mut max, mut sum) = (0.0f64, 0.0f64);
        for (g, w) in got.iter().zip(&want) {
            let e = (f64::from(g.to_f32()) - w).abs();
            max = max.max(e);
            sum += e;
        }
        let mean = sum / want.len() as f64;
        println!("qwen4 rows {rows}: max {max:.3e}, mean {mean:.3e}");
        assert!(
            max < 8e-3 && mean < 2e-3,
            "qwen4 rows {rows}: max {max}, mean {mean}"
        );
    }

    // Batched multi-frame attention (batch = 4, frame_seq = 68) matches 4 independent F64 frames.
    let batch = 4usize;
    let frame_seq = 68usize;
    let mut q_all = Vec::new();
    let mut k_all = Vec::new();
    let mut v_all = Vec::new();
    let mut want_all = Vec::new();
    for b in 0..batch {
        let seed = 700 + b as u64 * 11;
        let q = padded_hm_values(seed + 1, frame_seq, 0.25);
        let k = padded_hm_values(seed + 2, frame_seq, 2.0);
        let v = padded_hm_values(seed + 3, frame_seq, 2.0);
        want_all.extend(qwen4_attention_f64(&q, &k, &v, frame_seq));
        q_all.extend(q);
        k_all.extend(k);
        v_all.extend(v);
    }
    let qd = stream.clone_htod(&q_all)?;
    let kd = stream.clone_htod(&k_all)?;
    let vd = stream.clone_htod(&v_all)?;
    let mut out = stream.alloc_zeros::<bf16>(batch * frame_seq * Q4_DIM)?;
    ops.attention_batched(
        stream,
        &qd.as_view(),
        &kd.as_view(),
        &vd.as_view(),
        &mut out.as_view_mut(),
        frame_seq,
        batch,
    )?;
    let got = stream.clone_dtoh(&out)?;
    let (mut max, mut sum) = (0.0f64, 0.0f64);
    for (g, w) in got.iter().zip(&want_all) {
        let e = (f64::from(g.to_f32()) - w).abs();
        max = max.max(e);
        sum += e;
    }
    let mean = sum / want_all.len() as f64;
    println!("qwen4 batched (B={batch}, S={frame_seq}): max {max:.3e}, mean {mean:.3e}");
    assert!(
        max < 8e-3 && mean < 2e-3,
        "qwen4 batched attention: max {max}, mean {mean}"
    );
    Ok(())
}

#[test]
#[ignore = "needs Qwen 4 checkpoint (SIPHON_MODEL) and PyTorch ref (SIPHON_QWEN4_VISION_REF)"]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end PyTorch F32/BF16 parity, CUDA graph replay check, and latency benchmark"
)]
fn qwen4_vision_matches_pytorch() -> anyhow::Result<()> {
    let model = env::var("SIPHON_MODEL").context("set SIPHON_MODEL")?;
    let ref_path = env::var("SIPHON_QWEN4_VISION_REF")
        .unwrap_or_else(|_| "/tmp/qwen4_vision_ref.safetensors".to_owned());
    let checkpoint = Checkpoint::open(&model)?;
    let (vcfg, _vtoks) = Qwen4VisionConfig::load_with_tokens(std::path::Path::new(&model))?;
    let gpu = Gpu::new(0)?;
    let before = gpu.memory()?.pool_used;
    let mut tower = Qwen4VisionTower::load(&gpu, &checkpoint, &vcfg)?;
    let weights = gpu.memory()?.pool_used - before;
    println!(
        "qwen4 vision weights: {:.2} MiB",
        weights as f64 / (1024.0 * 1024.0)
    );
    tower.warmup()?;

    let ref_bytes = fs::read(&ref_path).with_context(|| format!("reading {ref_path}"))?;
    let ref_st = SafeTensors::deserialize(&ref_bytes)?;
    let cases = [("small", [1usize, 14, 16]), ("med", [1usize, 32, 32])];
    for (name, grid) in cases {
        let p_view = ref_st.tensor(&format!("{name}_patches"))?;
        anyhow::ensure!(p_view.dtype() == Dtype::F32);
        let patches: Vec<f32> = p_view
            .data()
            .as_chunks()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        let o_view = ref_st.tensor(&format!("{name}_out_f32"))?;
        anyhow::ensure!(o_view.dtype() == Dtype::F32);
        let want: Vec<f64> = o_view
            .data()
            .as_chunks()
            .0
            .iter()
            .map(|b| f64::from(f32::from_le_bytes(*b)))
            .collect();
        let bf_view = ref_st.tensor(&format!("{name}_out"))?;
        anyhow::ensure!(bf_view.dtype() == Dtype::BF16);
        let pt_bf16: Vec<f64> = bf_view
            .data()
            .as_chunks()
            .0
            .iter()
            .map(|b| f64::from(bf16::from_le_bytes(*b).to_f32()))
            .collect();
        let image = PreparedImage {
            grid,
            patches,
            hash: [0; 32],
        };

        // Run 1: primes cuBLASLt heuristics and captures the per-grid CUDA graph.
        let out_first = tower.encode(&image)?;
        let first_bits: Vec<u16> = gpu
            .stream()
            .clone_dtoh(&out_first)?
            .iter()
            .map(|x| x.to_bits())
            .collect();
        // Run 2: replays the captured CUDA graph — must be bit-identical to run 1.
        let out_replay = tower.encode(&image)?;
        let replay_raw = gpu.stream().clone_dtoh(&out_replay)?;
        let replay_bits: Vec<u16> = replay_raw.iter().map(|x| x.to_bits()).collect();
        assert_eq!(
            first_bits, replay_bits,
            "qwen4 {name}: CUDA graph replay differed from uncaptured priming pass"
        );
        let got: Vec<f64> = replay_raw.iter().map(|x| f64::from(x.to_f32())).collect();
        assert_eq!(got.len(), want.len());
        let err = compare(&got, &want, Q4_OUT_DIM);
        let pt_err = compare(&pt_bf16, &want, Q4_OUT_DIM);

        // Timed steady-state latency (10 runs)
        for _ in 0..3 {
            let _ = tower.encode(&image)?;
        }
        gpu.stream().synchronize()?;
        let t0 = Instant::now();
        let iters = 10;
        for _ in 0..iters {
            let _ = tower.encode(&image)?;
        }
        gpu.stream().synchronize()?;
        let ms = t0.elapsed().as_secs_f64() * 1000.0 / f64::from(iters);
        println!(
            "qwen4 {name} (grid={grid:?}, {} tokens): {err}, latency {ms:.2} ms",
            image.tokens()
        );
        println!("  PyTorch BF16 vs F32: {pt_err}");
        assert!(
            err.cosine > 0.9995
                && err.row_cosine >= pt_err.row_cosine
                && err.rel_rms <= pt_err.rel_rms,
            "qwen4 {name} parity vs F32: {err} (PyTorch BF16: {pt_err})"
        );
    }

    // Also verify large 1024x1024 ([1, 64, 64], 1024 visual tokens) graph capture + latency.
    let large = PreparedImage {
        grid: [1, 64, 64],
        patches: vec![0.1f32; 64 * 64 * 1536],
        hash: [0; 32],
    };
    let large_first = gpu.stream().clone_dtoh(&tower.encode(&large)?)?;
    let large_replay = gpu.stream().clone_dtoh(&tower.encode(&large)?)?;
    assert_eq!(large_first, large_replay, "qwen4 large replay mismatch");
    gpu.stream().synchronize()?;
    let t0 = Instant::now();
    for _ in 0..5 {
        let _ = tower.encode(&large)?;
    }
    gpu.stream().synchronize()?;
    println!(
        "qwen4 large (grid=[1, 64, 64], 1024 tokens): latency {:.2} ms",
        t0.elapsed().as_secs_f64() * 1000.0 / 5.0
    );

    // Verify batched multi-frame encoding (16 frames of [1, 16, 16]) matches single-frame
    // encoding, measure batched speedup, and verify host LRU embedding cache hits.
    let n_frames = 16usize;
    let frames: Vec<PreparedImage> = (0..n_frames)
        .map(|i| {
            let mut hash = [0u8; 32];
            hash[0] = i as u8;
            hash[1] = 0xA5;
            let patches = (0..16 * 16 * 1536)
                .map(|j| (((i * 131 + j * 17) % 251) as f32 / 125.0) - 1.0)
                .collect();
            PreparedImage {
                grid: [1, 16, 16],
                patches,
                hash,
            }
        })
        .collect();
    let frame_refs: Vec<&PreparedImage> = frames.iter().collect();
    let single0: Vec<f64> = gpu
        .stream()
        .clone_dtoh(&tower.encode(&frames[0])?)?
        .iter()
        .map(|x| f64::from(x.to_f32()))
        .collect();
    let single15: Vec<f64> = gpu
        .stream()
        .clone_dtoh(&tower.encode(&frames[15])?)?
        .iter()
        .map(|x| f64::from(x.to_f32()))
        .collect();

    // Prime batched graph + verify parity against single-frame encodes.
    let batch_outs = tower.encode_batch(&frame_refs)?;
    let b0: Vec<f64> = gpu
        .stream()
        .clone_dtoh(&batch_outs[0])?
        .iter()
        .map(|x| f64::from(x.to_f32()))
        .collect();
    let b15: Vec<f64> = gpu
        .stream()
        .clone_dtoh(&batch_outs[15])?
        .iter()
        .map(|x| f64::from(x.to_f32()))
        .collect();
    let c0 = compare(&b0, &single0, Q4_OUT_DIM);
    let c15 = compare(&b15, &single15, Q4_OUT_DIM);
    println!("qwen4 batched 16x[1,16,16] parity vs single: f0={c0}, f15={c15}");
    assert!(
        c0.cosine > 0.9995 && c15.cosine > 0.9995 && c0.row_cosine > 0.99 && c15.row_cosine > 0.99,
        "batched vs single mismatch: f0={c0}, f15={c15}"
    );

    gpu.stream().synchronize()?;
    let t_seq = Instant::now();
    for f in &frames {
        let _ = tower.encode(f)?;
    }
    gpu.stream().synchronize()?;
    let seq_ms = t_seq.elapsed().as_secs_f64() * 1000.0;

    let t_bat = Instant::now();
    let _ = tower.encode_batch(&frame_refs)?;
    gpu.stream().synchronize()?;
    let bat_ms = t_bat.elapsed().as_secs_f64() * 1000.0;
    println!(
        "qwen4 16-pair video ([1,16,16]): sequential {seq_ms:.2} ms vs batched {bat_ms:.2} ms ({:.2}x)",
        seq_ms / bat_ms
    );

    // Host LRU embedding cache: miss on first pass, 100% bit-identical hit on second pass.
    let (cached_miss, hits0) = tower.encode_many_cached(&frame_refs[..4])?;
    assert_eq!(hits0, 0);
    let miss_bits: Vec<Vec<u16>> = cached_miss
        .iter()
        .map(|s| {
            gpu.stream()
                .clone_dtoh(s)
                .unwrap()
                .iter()
                .map(|x| x.to_bits())
                .collect()
        })
        .collect();
    let t_hit = Instant::now();
    let (cached_hit, hits1) = tower.encode_many_cached(&frame_refs[..4])?;
    gpu.stream().synchronize()?;
    let hit_ms = t_hit.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(hits1, 4);
    for (i, s) in cached_hit.iter().enumerate() {
        let bits: Vec<u16> = gpu
            .stream()
            .clone_dtoh(s)?
            .iter()
            .map(|x| x.to_bits())
            .collect();
        assert_eq!(bits, miss_bits[i], "vision cache hit {i} differed");
    }
    println!("qwen4 vision cache 4-frame hit latency: {hit_ms:.2} ms");
    Ok(())
}
