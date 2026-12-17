//! Check a standalone cubin with the FP8 decode fixture and the real launchers.

#[path = "../../build/nvcc.rs"]
mod nvcc;

use std::{collections::BTreeMap, env, fs, path::PathBuf, process::Command, time::Instant};

use anyhow::{Context as _, ensure};

use super::{
    Attention, CAPACITY, F32_ERROR, Fixture, Gpu, HEAD_DIM, KvCache, KvFormat, Setup,
    assert_within, bf16, bf16_ulps, reference, run_fixture,
};

fn compile_candidate() -> anyhow::Result<Vec<u8>> {
    let arch = env!("SIPHON_CUDA_ARCH");
    let cluster = env!("SIPHON_CLUSTER16");
    let fast_math = if cfg!(fast_math) { "1" } else { "0" };
    for (key, built) in [
        ("SIPHON_CUDA_ARCH", arch),
        ("SIPHON_CLUSTER16", cluster),
        ("SIPHON_FAST_MATH", fast_math),
    ] {
        if let Ok(value) = env::var(key) {
            ensure!(
                value == built,
                "{key}={value} conflicts with the runner's {built}; run --prepare for this configuration"
            );
        }
    }

    let output =
        PathBuf::from(env::var_os("SIPHON_KERNEL_CHECK_DIR").context("use scripts/kernel-check")?)
            .join("attention_decode.cubin");
    let mut command = Command::new(nvcc::path());
    command
        .envs(nvcc::host_env())
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .args(nvcc::flags(arch, cluster == "1", cfg!(fast_math)));
    let start = Instant::now();
    let status = command
        .arg("-o")
        .arg(&output)
        .arg("src/ops/attention/attention_decode.cu")
        .status()
        .context("launching nvcc (run the tool through Pixi)")?;
    ensure!(
        status.success(),
        "attention_decode.cu compilation failed: {status}"
    );
    eprintln!(
        "attention_decode.cu {arch}, cluster16={cluster}, fast_math={fast_math}: compiled in {:.2} s",
        start.elapsed().as_secs_f64()
    );
    fs::read(output).context("reading candidate cubin")
}

fn compare_bits(position: usize, got: &[bf16], baseline: &[bf16]) -> anyhow::Result<bool> {
    ensure!(
        got.len() == baseline.len(),
        "output size mismatch at position {position}"
    );
    let mut differing = got
        .iter()
        .zip(baseline)
        .enumerate()
        .filter(|(_, (a, b))| a.to_bits() != b.to_bits());
    if let Some((index, (actual, expected))) = differing.next() {
        eprintln!(
            "position {position} output: {} bit mismatches, first at head {}, dim {}: \
             got {actual} (0x{:04x}), baseline {expected} (0x{:04x})",
            1 + differing.count(),
            index / HEAD_DIM,
            index % HEAD_DIM,
            actual.to_bits(),
            expected.to_bits(),
        );
        return Ok(false);
    }
    eprintln!(
        "position {position} output: all {} BF16 values are bit-exact",
        got.len()
    );
    Ok(true)
}

fn compare_reference(
    position: usize,
    got: &[bf16],
    want: &[f64],
    magnitude: &[f64],
) -> anyhow::Result<()> {
    ensure!(
        got.len() == want.len() && got.len() == magnitude.len(),
        "reference size mismatch"
    );
    let mut max_abs = 0.0f64;
    let mut max_ulps = 0;
    let mut nan = 0;
    let mut infinite = 0;
    for (&value, &expected) in got.iter().zip(want) {
        if value.is_nan() {
            nan += 1;
        } else if value.is_infinite() {
            infinite += 1;
        } else {
            max_abs = max_abs.max((value.to_f64() - expected).abs());
            max_ulps = max_ulps.max(bf16_ulps(value, bf16::from_f64(expected)));
        }
    }
    eprintln!(
        "position {position} vs F64: max abs {max_abs:.3e}, max BF16 ulps {max_ulps}, \
         NaN {nan}, Inf {infinite}"
    );
    assert_within(
        &format!("position {position} vs F64"),
        got,
        want,
        magnitude,
        F32_ERROR,
    );
    Ok(())
}

#[test]
#[ignore = "run via scripts/kernel-check to compile a candidate cubin"]
fn decode_fp8() -> anyhow::Result<()> {
    let bytes = compile_candidate()?;
    let exact = env::var_os("SIPHON_KERNEL_CHECK_ACCURACY").is_none();
    let mut baseline = BTreeMap::new();
    if exact {
        let setup = Setup::new()?;
        let cache = KvCache::global_with_format(setup.gpu.stream(), CAPACITY, KvFormat::Fp8)?;
        run_fixture(&setup, "global", cache, |position, _, _, got| {
            baseline.insert(position, got.to_vec());
            Ok(())
        })?;
    }

    let start = Instant::now();
    let gpu = Gpu::new(0)?;
    // SAFETY: the runner compiles the local attention source with its own build
    // configuration. The caller controls the source and must preserve the kernel ABI.
    let attention = unsafe { Attention::load_cubin(gpu.context(), &bytes)? };
    let setup = Setup {
        attention,
        fixture: Fixture::load("attention")?,
        gpu,
    };
    let cache = KvCache::global_with_format(setup.gpu.stream(), CAPACITY, KvFormat::Fp8)?;
    let mut all_exact = true;
    let mut checked = 0;
    run_fixture(&setup, "global", cache, |position, query, host, got| {
        if exact {
            let expected = baseline
                .remove(&position)
                .context("missing baseline position")?;
            all_exact &= compare_bits(position, got, &expected)?;
        }
        let (want, magnitude) = reference(query, &host.keys, &host.values, None, position);
        compare_reference(position, got, &want, &magnitude)?;
        checked += 1;
        Ok(())
    })?;
    ensure!(
        checked > 0 && baseline.is_empty(),
        "missing fixture outputs"
    );
    ensure!(all_exact, "FP8 decode differs from the prepared baseline");
    eprintln!(
        "checked {checked} positions in {:.2} s",
        start.elapsed().as_secs_f64()
    );
    Ok(())
}
