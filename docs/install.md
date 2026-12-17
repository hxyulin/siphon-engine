# Installation and CLI

The Inkling 2 Mini commands use `$MODEL_DIR` for a local checkpoint directory. [Official Inkling 2 Mini checkpoint](https://huggingface.co/thinkingmachines/Inkling-2-Mini).

## Linux with CUDA

Use an NVIDIA driver compatible with CUDA 13.5. Source builds auto-detect the local GPU via `nvidia-smi` (`sm_120a` on RTX 50-series / RTX PRO Blackwell, `sm_89` on RTX 40-series, `sm_86` on RTX 30-series / Ampere, `sm_80` on A100, and portable clusters `SIPHON_CLUSTER16=0` on non-GB202 Blackwell cards such as RTX 5080 / 5070 Ti). Container and headless builds default to GB202 Blackwell (`sm_120a`, `SIPHON_CLUSTER16=1`); override with `SIPHON_CUDA_ARCH=sm_86|sm_80|sm_89` or `SIPHON_CLUSTER16=0` when cross-compiling.

### Prebuilt binaries (zero CUDA Toolkit needed)

Download the archive matching your GPU from [GitHub Releases](https://github.com/hxyulin/siphon-engine/releases) (`sm120a-gb202` for RTX 5090 / RTX PRO 6000, `sm120a-portable` for RTX 5080 / 5070 Ti / 5070, or `sm89` for RTX 4090 / Ada). Because cubins are embedded in the single `siphon` binary, only the NVIDIA driver is needed at runtime.

### Install from crates.io

With Rust 1.89+ and CUDA 13.5 `nvcc` on `PATH` (or `CUDA_HOME` / `NVCC` set):

```sh
cargo install siphon-cli
```

### Container

Install the NVIDIA Container Toolkit, then build and run the image.

```sh
docker build -t siphon .
docker run --gpus all -p 127.0.0.1:8000:8000 -v "$MODEL_DIR:/model:ro" siphon \
  /model --host 0.0.0.0
```

Prebuilt images are published as `ghcr.io/hxyulin/siphon-engine` and tagged `sha-<commit>`.

### Build from source

[pixi](https://pixi.sh) supplies `nvcc`. The driver comes from the host.

```sh
pixi run cargo build --release -p siphon-cli
target/release/siphon serve "$MODEL_DIR"
```

For edit-to-benchmark work, use the optimized incremental Rust profile:

```sh
pixi run cargo build --profile iterate -p siphon-runtime --bin bench
target/iterate/bench "$MODEL_DIR" --contexts 0 --steps 20
```

Cargo reuses Rust code across edits in this profile. The CUDA build reuses cubins per translation unit. A CUDA source edit rebuilds its own cubin, and a header edit rebuilds the cubins that include it. Use the release profile for final performance measurements.

When cross-compiling without the target GPU attached, set `SIPHON_CUDA_ARCH=sm_86` for Ampere (RTX 3090 / 30-series), `SIPHON_CUDA_ARCH=sm_80` for A100, `SIPHON_CUDA_ARCH=sm_89` for Ada (RTX 40-series), or `SIPHON_CLUSTER16=0` for non-GB202 Blackwell (RTX 5080 / 5070 Ti / 5070). See the [hardware recipes](recipes.md) for launch options and [the engine notes](engine.md#rtx-4090-sm_89) for kernel differences.

### Qwen4 on Linux

Use `hf` to download the full RadixArk NVFP4 checkpoint, about 47 GB including the `tokenizer-compat/` directory that Siphon can read. Build from the repository root with a CUDA 13.5-compatible driver, Rust, and `pixi`. [Checkpoint files](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4/tree/main) · [Install the Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli).

```sh
export QWEN4_MODEL_DIR="$PWD/models/Qwen4-35B-A3B-NVFP4"
hf download RadixArk/Qwen4-35B-A3B-NVFP4 --local-dir "$QWEN4_MODEL_DIR"
pixi run cargo build --release -p siphon-cli --bin siphon
target/release/siphon serve "$QWEN4_MODEL_DIR" --weights nvfp4 --lm-head nvfp4 --kv fp8
```

The server binds to `127.0.0.1:8000` and reports `qwen4-35b-a3b` in `/v1/models`. The Linux binary needs the NVIDIA driver and checkpoint at runtime. Pixi supplies the CUDA toolkit at build time.

The same `siphon` binary also provides `siphon plan` (previewing GPU VRAM and pinned host RAM for `--kv fp8-host`) and `siphon bench` (direct throughput benchmarks, `--check-parity`, `--check-batch-parity`, and `--eval-ppl`).

```sh
target/release/siphon plan "$QWEN4_MODEL_DIR" --weights nvfp4 --kv fp8-host --streams 128 --context 16384
target/release/siphon bench "$QWEN4_MODEL_DIR" --weights nvfp4 --kv fp8 --lm-head nvfp4 --mtp --mtp-adaptive --steps 256
```

Use `--context` and `--streams` (up to `128`) with `siphon serve`, or `--capacity` and `--batch` with `siphon bench`. [Qwen4 deployment presets](qwen4.md#deployment-presets).

### Remote CUDA development

Keep a base clone on the GPU host. From that clone, use Worktrunk to create a persistent branch worktree and install its Pixi environment:

```sh
wt switch --create cuda-dev --base main --no-cd --execute pixi -- install --locked
```

From the local clone, use the remote worktree's path to build with its sources:

```sh
scripts/remote.sh --checkout gpu-box dev/siphon-engine.cuda-dev \
  cargo build --profile iterate -p siphon-runtime --bin bench
```

The checkout mode records the remote worktree's commit in the build. Each worktree has its own `.pixi` environment and reuses Pixi's package cache. Where `mbx` is installed, use `mbx` in place of `cargo` and let it manage Cargo build artifacts.

To run uncommitted local edits remotely, omit `--checkout` and give each local worktree its own mirror path. Keep benchmark output outside the mirror, which removes files absent from the local workspace. Use `--no-sync` to rerun against an existing mirror.

## Apple Silicon

Install the pinned MLX-LM runtime with [uv](https://docs.astral.sh/uv/). The server keeps the model loaded in a Python worker and serves one text sequence at a time. The default context limit is 8,192 tokens per request.

```sh
uv sync --project reference --locked
export SIPHON_MLX_PYTHON="$PWD/reference/.venv/bin/python"
cargo run --release -p siphon-cli -- serve "$MODEL_DIR"
```

## CLI tools

```sh
siphon inspect "$MODEL_DIR"
siphon plan "$MODEL_DIR" --free 32
siphon plan "$MODEL_DIR" --interactive
```

`inspect` lists model and weight metadata. `plan` estimates CUDA memory on Linux or macOS. Interactive planning prints the `siphon serve` command for the selected settings.

## Shell completions

Run `siphon completions --help` for the supported shells. The commands below load completions into your current shell when `siphon` is on your PATH.

- In Bash, run `source <(siphon completions bash)`.
- In Zsh, run `autoload -Uz compinit && compinit` if your shell has not initialized completions, then `source <(siphon completions zsh)`.
- In Fish, run `siphon completions fish | source`.

## CUDA benchmarks and tests

### Check a kernel edit

On the CUDA host, prepare the attention runner from a known-good version of the kernel. Then edit the CUDA source and run the selected case:

```sh
pixi run scripts/kernel-check attention --case decode-fp8 --prepare
flock /tmp/gpu.lock pixi run scripts/kernel-check attention --case decode-fp8
```

The FP8 decode case compiles only `attention.cu` and runs the existing attention fixture through the Rust launchers. It compares the BF16 output against the prepared cubin and checks the independent F64 reference. Use `--accuracy` when the arithmetic is expected to change and the F64 tolerance is the contract. Rerun `--prepare` after changing Rust launchers or the CUDA build configuration. Where `mbx` is available, pass `--cargo mbx` to the preparation command.

### Reload kernels during a decode benchmark

On the GPU host, build the benchmark once and start a reload session:

```sh
pixi run cargo build --profile iterate -p siphon-runtime --bin bench
flock /tmp/gpu.lock pixi run target/iterate/bench "$MODEL_DIR" \
  --contexts 0 --steps 20 --weights fp8 --output-projection mxfp8 \
  --lm-head nvfp4 --kv fp8 --reload-kernels
```

The session runs the embedded baseline first. From a second shell, compile the edited attention source using the benchmark build's CUDA architecture, cluster mode, and fast-math flags. For an RTX 5090 with the default settings:

```sh
candidate=$(mktemp target/attention.XXXXXX)
pixi run nvcc -cubin -O3 -std=c++20 -lineinfo -arch=sm_120a -DSIPHON_CLUSTER16=1 \
  -I crates/siphon-runtime/src/ops/include \
  crates/siphon-runtime/src/ops/attention/attention.cu -o "$candidate" &&
  mv "$candidate" target/attention.cubin
```

Type `reload attention target/attention.cubin` to install the cubin and run again. Use the cubin stem as the module name, such as `norm`, `elementwise`, `expert_matmul`, or `linear_nvfp4_rows`. Reloads accumulate for the session. The plain decode model supports all cubins in `src/ops/cubins.txt` apart from the separate draft and vision modules.

Use `run` to repeat with the current modules, or `quit` to exit. The benchmark keeps weights resident, clears sequence state before each context, and recaptures CUDA graphs after successful reloads. Use cubins built from trusted source with the same kernel arguments and launch contracts. Changes to the Rust launchers or those contracts require rebuilding and restarting the benchmark. To test a kernel that prepares weights at startup, start a fresh model with that kernel.

### Model tests and benchmarks

Set `CAPTURE` to an MLX-LM reference capture for commands that take a prompt.

```sh
pixi run cargo test --workspace
pixi run cargo build --release -p siphon-runtime --bin bench
target/release/bench "$MODEL_DIR" --contexts 0,32768 --weights fp8 --kv fp8
target/release/bench "$MODEL_DIR" --prefill 8192,32768 --weights fp8 --kv fp8
target/release/bench "$MODEL_DIR" --prompt "$CAPTURE" --spec auto --weights fp8 --kv fp8
target/release/bench "$MODEL_DIR" --batch 1,2,4,8 --prompt "$CAPTURE" --contexts 0 --weights fp8 --kv fp8
```

## Project layout

| Path | Contents |
| --- | --- |
| [`crates/siphon`](../crates/siphon) (`siphon-engine`) | Config parsing, the memory-mapped safetensors checkpoint and GPU memory planning |
| [`crates/siphon-cli`](../crates/siphon-cli) | The `siphon` command, HTTP server, terminal memory planner, and shell completions |
| [`crates/siphon-runtime`](../crates/siphon-runtime) | Paired CUDA sources and Rust launchers (`src/ops`), the model, the drafts and speculation, and the `bench`, `eval`, `parity` and `dspark` binaries |
| [`crates/siphon-mlx`](../crates/siphon-mlx) | Baseline token generation through an MLX-LM worker on Apple Silicon |
| [`reference`](../reference) | MLX-LM captures and kernel fixtures, run on a Mac with uv |
| [`scripts`](../scripts) | Remote sync, the PDL read-order audit and profiling scripts |

## Acknowledgements

- [MLX-LM](https://github.com/ml-explore/mlx-lm)'s Inkling model is the numerical reference.
- [vLLM](https://github.com/vllm-project/vllm)'s Inkling kernels define the activation quantization that the quantized prefill path follows.
- [Ingine](https://github.com/satellitedown/inkling-2-mini-abliterated-ingine), another engine for this model, informed the speculation design: confidence-chosen verify widths and a shortlist draft head.
- [CUTLASS](https://github.com/NVIDIA/cutlass)'s sm_120 grouped GEMM informed the tile shape of the quantized expert GEMM.
