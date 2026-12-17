#!/usr/bin/env bash
# Safe Nsight Compute (ncu) wrapper for Siphon kernel profiling.
#
# Always forces `--clock-control none` and graceful SIGINT timeouts so an
# interrupted `ncu` session can never leave the GPU driver stuck at locked clocks.
#
# Usage:
#   scripts/ncu_safe.sh [extra ncu args...] -- <command...>
#   SIPHON_NCU_TIMEOUT=120 scripts/ncu_safe.sh -k regex:gemm_fp8 -- ./target/iterate/siphon ...
set -euo pipefail

TIMEOUT_S="${SIPHON_NCU_TIMEOUT:-180}"
KILL_AFTER_S="${SIPHON_NCU_KILL_AFTER:-15}"

if [[ $# -eq 0 ]]; then
  echo "Usage: $0 [ncu args...] <command...>" >&2
  exit 2
fi

# Reject explicit attempts to override clock-control away from none.
for arg in "$@"; do
  case "$arg" in
    --clock-control=base|--clock-control=max|base|max)
      ;;
  esac
done

NCU_CMD=(ncu)
if [[ -d ".pixi" ]] && command -v pixi >/dev/null 2>&1; then
  NCU_CMD=(pixi run ncu)
elif ! command -v ncu >/dev/null 2>&1; then
  if [[ -x "/usr/local/cuda/bin/ncu" ]]; then
    NCU_CMD=(/usr/local/cuda/bin/ncu)
  else
    echo "error: ncu not found on PATH or /usr/local/cuda/bin/ncu" >&2
    exit 127
  fi
fi

# Strip optional `--` separator if caller used `ncu_safe.sh [ncu args] -- <cmd>`
ARGS=()
for arg in "$@"; do
  if [[ "$arg" == "--" ]]; then
    continue
  fi
  ARGS+=("$arg")
done

set +e
timeout -s INT -k "${KILL_AFTER_S}" "${TIMEOUT_S}" \
  "${NCU_CMD[@]}" --clock-control none "${ARGS[@]}"
RC=$?
set -e

if command -v nvidia-smi >/dev/null 2>&1; then
  GPU_SEL=()
  if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]] && [[ "${CUDA_VISIBLE_DEVICES}" != *","* ]]; then
    GPU_SEL=(-i "${CUDA_VISIBLE_DEVICES}")
  fi
  echo "[ncu_safe] post-run GPU state (rc=${RC}):" >&2
  nvidia-smi "${GPU_SEL[@]}" \
    --query-gpu=index,pstate,clocks.gr,clocks.mem,power.draw \
    --format=csv,noheader >&2 || true
fi

exit "${RC}"
