#!/usr/bin/env bash
# Fast single-command CUDA optimization gate for Siphon kernels.
#
# Runs:
#   1. Multi-arch `ptxas -v` 0-spill / 0-stack check on the target `.cu` file
#   2. Optional scoped `scripts/pdl_audit.py <module>`
#   3. Optional `--profile iterate` targeted unit test (`--test-threads=1`)
#
# Works both on pixi-managed hosts (`.pixi/`) and raw CUDA 13.5 containers.
#
# Example:
#   scripts/opt_gate.sh --module linear_fp8 --arches sm_120a,sm_89,sm_86 --test linear_fp8
#   scripts/opt_gate.sh --module qwen4_hc --arches sm_120a --test qwen4_ops
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

MODULE=""
ARCHES="${SIPHON_OPT_ARCHES:-sm_120a}"
TEST_NAME=""
TEST_FILTER=""
RUN_PDL=0
RUN_SPILL=1
PROFILE="${SIPHON_OPT_PROFILE:-iterate}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --module) MODULE="$2"; shift 2 ;;
    --arches) ARCHES="$2"; shift 2 ;;
    --test) TEST_NAME="$2"; shift 2 ;;
    --filter) TEST_FILTER="$2"; shift 2 ;;
    --pdl) RUN_PDL=1; shift ;;
    --no-spill) RUN_SPILL=0; shift ;;
    --profile) PROFILE="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,18p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

RUN_PREFIX=()
if [[ -d ".pixi" ]] && command -v pixi >/dev/null 2>&1; then
  RUN_PREFIX=(pixi run)
fi

NVCC_BIN="${NVCC:-}"
if [[ -z "$NVCC_BIN" ]]; then
  if [[ ${#RUN_PREFIX[@]} -gt 0 ]]; then
    NVCC_BIN="nvcc"
  elif [[ -x "/usr/local/cuda/bin/nvcc" ]]; then
    NVCC_BIN="/usr/local/cuda/bin/nvcc"
  else
    NVCC_BIN="nvcc"
  fi
fi

module_cu_path() {
  case "$1" in
    linear_fp8)  echo "crates/siphon-cuda/src/ops/linear_fp8/linear_fp8.cu" ;;
    linear_rows) echo "crates/siphon-cuda/src/ops/linear_rows/linear_rows.cu" ;;
    linear)      echo "crates/siphon-cuda/src/ops/linear/linear.cu" ;;
    qwen4_*|laminar_*)
      local found
      found="$(ls -t target/*/build/siphon-cuda-*/out/"$1".cu 2>/dev/null | head -n 1 || true)"
      if [[ -n "$found" ]]; then
        echo "$found"
      else
        echo "crates/siphon-cuda/src/ops/$1/$1.cu"
      fi
      ;;
    *)
      if [[ -f "$1" ]]; then
        echo "$1"
      else
        echo "crates/siphon-cuda/src/ops/$1/$1.cu"
      fi
      ;;
  esac
}

if [[ "$RUN_SPILL" -eq 1 && -n "$MODULE" ]]; then
  CU_PATH="$(module_cu_path "$MODULE")"
  if [[ ! -f "$CU_PATH" ]]; then
    echo "[opt_gate] ERROR: CUDA source not found: $CU_PATH" >&2
    exit 1
  fi
  TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/siphon-opt-gate.XXXXXX")"
  trap 'rm -rf "$TMP_DIR"' EXIT

  IFS=',' read -ra ARCH_LIST <<< "$ARCHES"
  for arch in "${ARCH_LIST[@]}"; do
    EXTRA_DEFS=()
    case "$arch" in
      sm_120a) EXTRA_DEFS=(-DSIPHON_SM89=0 -DSIPHON_CLUSTER16=1) ;;
      *)       EXTRA_DEFS=(-DSIPHON_SM89=1 -DSIPHON_CLUSTER16=0) ;;
    esac
    echo "[opt_gate] ptxas spill check: $CU_PATH ($arch)"
    LOG="$TMP_DIR/ptxas_${arch}.log"
    "${RUN_PREFIX[@]}" "$NVCC_BIN" -cubin -O3 -std=c++20 -lineinfo \
      -arch="$arch" -Icrates/siphon-cuda/src/ops/include \
      "${EXTRA_DEFS[@]}" -Xptxas=-v \
      "$CU_PATH" -o "$TMP_DIR/out_${arch}.cubin" 2>"$LOG"

    python3 - "$LOG" "$arch" <<'PY'
import re, sys
log_path, arch = sys.argv[1], sys.argv[2]
text = open(log_path).read()
cur_fn = "<unknown>"
bad = []
max_regs = 0
kernels = 0
for line in text.splitlines():
    m = re.search(r"Compiling entry function '([^']+)'", line)
    if m:
        cur_fn = m.group(1)
        kernels += 1
    m_reg = re.search(r"Used (\d+) registers", line)
    if m_reg:
        max_regs = max(max_regs, int(m_reg.group(1)))
    m_sp = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", line)
    if m_sp:
        st, ss, sl = map(int, m_sp.groups())
        if st > 0 or ss > 0 or sl > 0:
            bad.append((cur_fn, st, ss, sl))
if bad:
    print(f"[opt_gate] FAIL ({arch}): {len(bad)}/{kernels} kernels have spills/stack:", file=sys.stderr)
    for fn, st, ss, sl in bad[:20]:
        print(f"  {fn}: stack={st}B spill_stores={ss}B spill_loads={sl}B", file=sys.stderr)
    sys.exit(1)
print(f"[opt_gate] PASS ({arch}): {kernels} kernels, 0 spills, 0 B stack (max {max_regs} regs)")
PY
  done
fi

if [[ "$RUN_PDL" -eq 1 && -n "$MODULE" ]]; then
  echo "[opt_gate] pdl_audit.py $MODULE"
  "${RUN_PREFIX[@]}" python3 scripts/pdl_audit.py "$MODULE"
fi

if [[ -n "$TEST_NAME" ]]; then
  echo "[opt_gate] cargo test --profile $PROFILE -p siphon-cuda --test $TEST_NAME"
  TEST_ARGS=(--test-threads=1)
  if [[ -n "$TEST_FILTER" ]]; then
    TEST_ARGS=("$TEST_FILTER" --test-threads=1)
  fi
  "${RUN_PREFIX[@]}" cargo test --profile "$PROFILE" -p siphon-cuda --test "$TEST_NAME" -- "${TEST_ARGS[@]}"
fi

echo "[opt_gate] ALL CHECKS PASSED"
