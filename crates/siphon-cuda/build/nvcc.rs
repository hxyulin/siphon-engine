//! Compiler selection and cubin flags shared by Cargo and kernel verification.

use std::{env, path::PathBuf};

pub(super) fn path() -> PathBuf {
    env::var_os("NVCC")
        .map(PathBuf::from)
        .or_else(|| env::var_os("CUDA_HOME").map(|root| PathBuf::from(root).join("bin/nvcc")))
        .unwrap_or_else(|| PathBuf::from("nvcc"))
}

pub(super) fn flags(arch: &str, cluster16: bool, fast_math: bool) -> Vec<String> {
    let sm89 = arch != "sm_120a";
    let mut flags = [
        "-cubin",
        "-O3",
        "-std=c++20",
        "-lineinfo",
        "-I",
        "src/ops/include",
    ]
    .map(str::to_owned)
    .to_vec();
    flags.push(format!("-arch={arch}"));
    flags.push(format!("-DSIPHON_SM89={}", u8::from(sm89)));
    flags.push(format!("-DSIPHON_CLUSTER16={}", u8::from(cluster16)));
    if fast_math {
        flags.extend([
            "--use_fast_math".to_owned(),
            "-DSIPHON_FAST_MATH=1".to_owned(),
        ]);
    }
    flags
}
